"""subtitle-aligner FastAPI 应用入口。"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from subtitle_aligner.api import routes_system, routes_tasks
from subtitle_aligner.core.pipeline import SubtitlePipeline
from subtitle_aligner.runtime.worker import SingleGpuQueueWorker
from subtitle_aligner.settings import Settings, get_settings

OPENAPI_TAGS = [
    {
        "name": "系统",
        "description": "健康检查、队列水位与显存释放。",
    },
    {
        "name": "字幕对齐 v1",
        "description": (
            "独立字幕生成与强制对齐异步任务接口（纯内存单卡 FIFO 队列 + 空闲 TTL 自动卸载显存）。\n\n"
            "调用方只需轮询 `GET /status/{task_id}` 获取 `0~100` 实时进度。"
        ),
    },
    {
        "name": "产物下载",
        "description": "下载 `output.srt` / `words.json` / `summary.json`（支持 `Authorization: Bearer` 或 `?token=`）。",
    },
]


def create_app(settings: Settings | None = None, pipeline: SubtitlePipeline | None = None) -> FastAPI:
    cfg = settings or get_settings()
    pipe = pipeline or SubtitlePipeline(settings=cfg)
    worker = SingleGpuQueueWorker(pipeline=pipe)
    cleanup_stop = threading.Event()

    def _cleanup_loop() -> None:
        interval_sec = max(60.0, cfg.cleanup_interval_minutes * 60.0)
        while not cleanup_stop.wait(interval_sec):
            try:
                res = worker.cleanup_expired(cfg.cleanup_retention_hours)
                if res["removed_dirs"] or res["removed_jobs"]:
                    print(
                        f"[Cleanup] removed_dirs={res['removed_dirs']} removed_jobs={res['removed_jobs']} "
                        f"(retention={res['retention_hours']}h)",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[Cleanup] error: {exc}", flush=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.api_token:
            print(f"[Auth] Bearer Token authentication enabled (config={cfg.config_path.name})", flush=True)
        else:
            print("[Auth] WARNING: api.token is empty, authentication disabled (local dev only!)", flush=True)

        cleanup_thread = None
        if cfg.cleanup_enabled:
            if cfg.cleanup_on_startup:
                res = worker.cleanup_expired(cfg.cleanup_retention_hours)
                print(
                    f"[Cleanup] startup check: removed_dirs={res['removed_dirs']} "
                    f"(retention={cfg.cleanup_retention_hours}h, interval={cfg.cleanup_interval_minutes}m)",
                    flush=True,
                )
            cleanup_stop.clear()
            cleanup_thread = threading.Thread(target=_cleanup_loop, daemon=True, name="subtitle-cleanup")
            cleanup_thread.start()
        yield
        cleanup_stop.set()
        if cleanup_thread is not None:
            cleanup_thread.join(timeout=2)
        worker.shutdown()

    app = FastAPI(
        title="Subtitle Aligner 字幕生成与强制对齐服务",
        version="0.1.0",
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.pipeline = pipe
    app.state.worker = worker

    app.include_router(routes_system.router)
    app.include_router(routes_tasks.router)
    app.include_router(routes_tasks.control_router)
    app.include_router(routes_tasks.files_router)
    return app


app = create_app()
