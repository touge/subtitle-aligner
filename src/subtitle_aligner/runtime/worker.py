from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from subtitle_aligner.core.pipeline import SubtitlePipeline
from subtitle_aligner.core.srt_exporter import export_artifacts
from subtitle_aligner.exceptions import SubtitleAlignerError, TaskCancelledError
from subtitle_aligner.schemas import AlignRequest


@dataclass
class QueueJob:
    task_id: str
    request: AlignRequest
    work_dir: Path
    status: str = "queued"           # queued | running | cancelling | cancelled | done | failed
    queue_status: str = "pending"    # pending | processing | completed | failed
    stage: str = "queued"
    progress: float = 0.0
    message: str = "任务已入队"
    error: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


class SingleGpuQueueWorker:
    """纯内存单卡 FIFO 串行任务执行器（防多任务并发 OOM）。"""

    def __init__(self, pipeline: SubtitlePipeline) -> None:
        self.pipeline = pipeline
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[str] = deque()
        self._jobs: dict[str, QueueJob] = {}
        self._active_task_id: str | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="subtitle-gpu-worker")
        self._thread.start()

    def enqueue(self, task_id: str, request: AlignRequest, work_dir: Path) -> QueueJob:
        work_dir.mkdir(parents=True, exist_ok=True)
        job = QueueJob(task_id=task_id, request=request, work_dir=work_dir)
        with self._cond:
            self._jobs[task_id] = job
            self._queue.append(task_id)
            pos = len(self._queue)
            if self._active_task_id is not None:
                job.message = f"排队中（前方 {pos - 1} 个任务）"
            self._cond.notify_all()
        return job

    def get_job(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(task_id)
            if job is None:
                return None
            q_list = list(self._queue)
            queue_pos = (q_list.index(task_id) + 1) if task_id in q_list else 0
            return {
                "task_id": job.task_id,
                "mode": job.request.mode,
                "status": job.status,
                "queue_status": job.queue_status,
                "stage": job.stage,
                "progress": round(job.progress, 1),
                "message": job.message,
                "queue_position": queue_pos,
                "queue_size": len(self._queue),
                "error": job.error,
                "summary": job.summary,
                "work_dir": str(job.work_dir),
                "created_at": job.created_at,
                "updated_at": job.updated_at,
                "finished_at": job.finished_at,
            }

    def cancel_job(self, task_id: str) -> dict[str, Any] | None:
        with self._cond:
            job = self._jobs.get(task_id)
            if job is None:
                return None
            if job.status in {"done", "failed", "cancelled"}:
                return {"task_id": task_id, "status": job.status, "message": "任务已结束，无需取消"}

            job.cancel_event.set()
            if task_id in self._queue:
                self._queue.remove(task_id)
                job.status = "cancelled"
                job.queue_status = "failed"
                job.stage = "cancelled"
                job.message = "已从排队队列移出"
                job.error = {"code": "TASK_CANCELLED", "message": "任务在排队期间被取消"}
                job.finished_at = time.time()
                job.updated_at = job.finished_at
                return {"task_id": task_id, "status": "cancelled", "message": job.message}

            job.status = "cancelling"
            job.stage = "cancelling"
            job.message = "正在中止执行中的任务..."
            job.updated_at = time.time()
            return {"task_id": task_id, "status": "cancelling", "message": job.message}

    def get_runtime_state(self) -> dict[str, Any]:
        with self._lock:
            reg_status = self.pipeline.registry.status()
            active = self._active_task_id
            q_size = len(self._queue)
        return {
            "vram_idle": (active is None) and (not reg_status["loaded_models"]),
            "active_task_id": active,
            "queue_size": q_size,
            **reg_status,
        }

    def free_if_idle(self, wait_timeout_sec: float = 10.0) -> tuple[bool, dict[str, Any]]:
        """若当前无活跃任务则立即卸载全部模型归还显存。

        若活跃任务处于 cancelling 状态（或 cancel_event 已置位），短暂等待推理线程退出后再卸载；
        若仍在正常执行或超时未退出，则不会误杀任务，并返回 freed=False 与明确 reason。
        """
        waited = False
        wait_start = time.monotonic()
        with self._cond:
            if self._active_task_id is not None:
                active_job = self._jobs.get(self._active_task_id)
                if active_job is not None and (
                    active_job.status == "cancelling" or active_job.cancel_event.is_set()
                ):
                    waited = True
                    deadline = wait_start + max(0.0, float(wait_timeout_sec))
                    while self._active_task_id is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        self._cond.wait(timeout=remaining)

            wait_sec = round(time.monotonic() - wait_start, 3) if waited else 0.0
            if self._active_task_id is not None:
                reason = "cancel_timeout" if waited else "task_running"
                state = self.get_runtime_state()
                state["freed"] = False
                state["waited_for_cancel"] = waited
                state["wait_sec"] = wait_sec
                state["reason"] = reason
                print(
                    f"[Free] NOT released: reason={reason} active_task_id={self._active_task_id} "
                    f"waited={waited} wait_sec={wait_sec}s",
                    flush=True,
                )
                return False, state

            self.pipeline.registry.unload_all_models()
            state = self.get_runtime_state()
            state["freed"] = True
            state["waited_for_cancel"] = waited
            state["wait_sec"] = wait_sec
            state["reason"] = "released_after_cancel" if waited else "released"
            print(
                f"[Free] Released all models: waited={waited} wait_sec={wait_sec}s "
                f"vram_idle={state['vram_idle']}",
                flush=True,
            )
            return True, state

    def cleanup_expired(self, retention_hours: int) -> dict[str, int]:
        root = self.pipeline.settings.subtitle_work_dir
        removed_dirs = 0
        removed_jobs = 0
        if retention_hours <= 0:
            return {"removed_dirs": 0, "removed_jobs": 0, "retention_hours": retention_hours}

        cutoff = time.time() - retention_hours * 3600.0
        with self._lock:
            active_id = self._active_task_id
            queued_ids = set(self._queue)
            stale_ids = [
                tid
                for tid, j in self._jobs.items()
                if tid != active_id and tid not in queued_ids and (j.finished_at or j.updated_at) < cutoff
            ]
            for tid in stale_ids:
                self._jobs.pop(tid, None)
                removed_jobs += 1

        if root.exists():
            for child in root.iterdir():
                if not child.is_dir():
                    continue
                if child.name == active_id or child.name in queued_ids:
                    continue
                try:
                    if child.stat().st_mtime < cutoff:
                        shutil.rmtree(child, ignore_errors=True)
                        removed_dirs += 1
                except OSError:
                    pass
        return {"removed_dirs": removed_dirs, "removed_jobs": removed_jobs, "retention_hours": retention_hours}

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            if self._active_task_id and self._active_task_id in self._jobs:
                self._jobs[self._active_task_id].cancel_event.set()
            self._cond.notify_all()
        self._thread.join(timeout=3.0)
        self.pipeline.registry.unload_all_models()

    @staticmethod
    def _write_error_file(work_dir: Path, err_obj: dict[str, Any], tb: str | None = None) -> None:
        try:
            payload = dict(err_obj)
            if tb:
                payload["traceback"] = tb
            (work_dir / "error.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop and not self._queue:
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return
                task_id = self._queue.popleft()
                job = self._jobs.get(task_id)
                if job is None or job.cancel_event.is_set():
                    continue
                self._active_task_id = task_id
                job.status = "running"
                job.queue_status = "processing"
                job.stage = "running"
                job.progress = 1.0
                job.message = "开始处理..."
                job.updated_at = time.time()

            def _on_progress(pct: float, msg: str, _job: QueueJob = job) -> None:
                with self._lock:
                    _job.progress = max(_job.progress, float(pct))
                    _job.message = msg
                    _job.updated_at = time.time()

            try:
                result = self.pipeline.run(
                    job.request,
                    on_progress=_on_progress,
                    cancel_event=job.cancel_event,
                )
                export_artifacts(result, job.work_dir)
                with self._lock:
                    job.status = "done"
                    job.queue_status = "completed"
                    job.stage = "completed"
                    job.progress = 100.0
                    job.message = "字幕生成与对齐完成"
                    job.summary = result.summary.model_dump()
                    job.finished_at = time.time()
                    job.updated_at = job.finished_at
            except TaskCancelledError as exc:
                err_obj = {"code": exc.code, "message": exc.message, "details": exc.details}
                self._write_error_file(job.work_dir, err_obj)
                with self._lock:
                    job.status = "cancelled"
                    job.queue_status = "failed"
                    job.stage = "cancelled"
                    job.message = exc.message
                    job.error = err_obj
                    job.finished_at = time.time()
                    job.updated_at = job.finished_at
            except SubtitleAlignerError as exc:
                err_obj = {"code": exc.code, "message": exc.message, "details": exc.details}
                self._write_error_file(job.work_dir, err_obj, tb=traceback.format_exc())
                with self._lock:
                    job.status = "failed"
                    job.queue_status = "failed"
                    job.stage = "failed"
                    job.message = exc.message
                    job.error = err_obj
                    job.finished_at = time.time()
                    job.updated_at = job.finished_at
            except Exception as exc:
                err_obj = {"code": "INTERNAL_ERROR", "message": str(exc)}
                self._write_error_file(job.work_dir, err_obj, tb=traceback.format_exc())
                with self._lock:
                    job.status = "failed"
                    job.queue_status = "failed"
                    job.stage = "failed"
                    job.message = str(exc)
                    job.error = err_obj
                    job.finished_at = time.time()
                    job.updated_at = job.finished_at
            finally:
                with self._cond:
                    self._active_task_id = None
                    self._cond.notify_all()
