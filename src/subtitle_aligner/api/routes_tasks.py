"""API v1：字幕生成与强制对齐任务路由。"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path as ApiPath, Request, UploadFile
from fastapi.responses import FileResponse

from subtitle_aligner.api.schemas import (
    AlignResultResponse,
    AlignStatusResponse,
    AlignSubmitResponse,
    StandardEnvelope,
    TaskStatusResponse,
)
from subtitle_aligner.api.security import verify_media_token, verify_token
from subtitle_aligner.schemas import AlignRequest, SubtitleMode

ALLOWED_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma")
ALLOWED_DOWNLOAD_FILES = {"output.srt", "words.json", "summary.json"}

# 版本化业务路由：/v1/align/...
router = APIRouter(prefix="/v1/align", tags=["字幕对齐 v1"], dependencies=[Depends(verify_token)])

# 根路径调度路由：/status/{task_id}、/cancel/{task_id}
control_router = APIRouter(tags=["字幕对齐 v1"], dependencies=[Depends(verify_token)])

# 文件下载路由（额外允许 ?token= 查询参数）
files_router = APIRouter(tags=["产物下载"], dependencies=[Depends(verify_media_token)])


def _read_uploaded_text(upload: UploadFile) -> str:
    raw = upload.file.read()
    return raw.decode("utf-8-sig", errors="replace")


@router.post(
    "",
    summary="提交字幕生成 / 强制对齐任务",
    response_model=AlignSubmitResponse,
    description=(
        "支持三种显式模式：`align`（原稿强制对齐）、`realign_srt`（旧 SRT 重对齐）、`transcribe`（无稿纯识别+对齐）。\n\n"
        "- 音频可通过 `audio` 上传，或同机通过 `audio_path` 传递绝对路径；\n"
        "- 原稿可通过 `script` 文件、`script_text` 文本或 `script_path` 传递；\n"
        "- 旧 SRT 可通过 `srt` 文件或 `srt_path` 传递。"
    ),
)
def submit_align_task(
    request: Request,
    mode: SubtitleMode = Form(default="align", description="工作模式：align | realign_srt | transcribe"),
    audio: UploadFile | None = File(default=None, description="上传音频文件（与 audio_path 二选一）"),
    audio_path: str | None = Form(default=None, description="同机音频绝对路径（与 audio 二选一）"),
    script: UploadFile | None = File(default=None, description="align 模式：上传原稿文件"),
    script_text: str | None = Form(default=None, description="align 模式：直接传原稿纯文本"),
    script_path: str | None = Form(default=None, description="align 模式：同机原稿绝对路径"),
    srt: UploadFile | None = File(default=None, description="realign_srt 模式：上传旧 SRT 文件"),
    srt_path: str | None = Form(default=None, description="realign_srt 模式：同机旧 SRT 绝对路径"),
    language: str | None = Form(default=None, description="语言（默认读取 config.yaml，如 Chinese）"),
    max_chars_per_line: float | None = Form(default=None, ge=6.0, le=60.0),
    min_chars_per_line: float | None = Form(default=None, ge=1.0, le=20.0),
    pause_split_threshold_sec: float | None = Form(default=None, ge=0.05, le=3.0),
    strip_all_punct: bool | None = Form(default=None, description="最终字幕去除全部标点（句中停顿转空格，保留 Orch-OR/3.14）"),
    strip_trailing_punct: bool | None = Form(default=None),
    strip_markdown: bool | None = Form(default=None),
    strip_bracketed_notes: bool | None = Form(default=None),
    pad_start_ms: int | None = Form(default=None, ge=0, le=1000),
    pad_end_ms: int | None = Form(default=None, ge=0, le=1000),
    min_gap_ms: int | None = Form(default=None, ge=0, le=500),
    snap_edges: bool | None = Form(default=None, description="首条顶 00:00:00、末条顶音频总时长"),
) -> dict:
    settings = request.app.state.settings
    worker = request.app.state.worker

    # 1. 参数前置校验（避免无效请求创建空目录）
    if audio is None and not (audio_path and os.path.isfile(audio_path)):
        raise HTTPException(status_code=400, detail="请上传音频文件或提供有效的服务端 audio_path")
    ext = os.path.splitext((audio.filename if audio else audio_path) or "")[1].lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的音频后缀 '{ext or '(无后缀)'}'，支持：{', '.join(ALLOWED_AUDIO_EXTS)}",
        )

    resolved_script: str | None = None
    if mode == "align":
        if script is not None:
            resolved_script = _read_uploaded_text(script)
        elif script_text and script_text.strip():
            resolved_script = script_text
        elif script_path:
            if not os.path.isfile(script_path):
                raise HTTPException(status_code=400, detail=f"指定的 script_path 不存在：{script_path}")
            resolved_script = Path(script_path).read_text(encoding="utf-8-sig")
        if not (resolved_script and resolved_script.strip()):
            raise HTTPException(status_code=400, detail="align 模式必须提供 script、script_text 或 script_path")

    resolved_srt: str | None = None
    if mode == "realign_srt":
        if srt is not None:
            resolved_srt = _read_uploaded_text(srt)
        elif srt_path:
            if not os.path.isfile(srt_path):
                raise HTTPException(status_code=400, detail=f"指定的 srt_path 不存在：{srt_path}")
            resolved_srt = Path(srt_path).read_text(encoding="utf-8-sig")
        if not (resolved_srt and resolved_srt.strip()):
            raise HTTPException(status_code=400, detail="realign_srt 模式必须提供 srt 或 srt_path")

    # 2. 创建任务工作区并落盘上传音频
    task_id = uuid.uuid4().hex[:12]
    work_dir = settings.subtitle_work_dir / task_id
    work_dir.mkdir(parents=True, exist_ok=True)

    if audio is not None:
        in_audio = work_dir / f"input{ext}"
        with open(in_audio, "wb") as f:
            shutil.copyfileobj(audio.file, f, length=8 * 1024 * 1024)
    else:
        in_audio = Path(audio_path).resolve()  # type: ignore[arg-type]

    align_req = AlignRequest(
        mode=mode,
        audio_path=in_audio,
        script_text=resolved_script,
        srt_text=resolved_srt,
        language=language or settings.aligner_language,
        max_chars_per_line=max_chars_per_line if max_chars_per_line is not None else settings.max_chars_per_line,
        min_chars_per_line=min_chars_per_line if min_chars_per_line is not None else settings.min_chars_per_line,
        pause_split_threshold_sec=(
            pause_split_threshold_sec
            if pause_split_threshold_sec is not None
            else settings.pause_split_threshold_sec
        ),
        strip_all_punct=strip_all_punct if strip_all_punct is not None else settings.strip_all_punct,
        strip_trailing_punct=(
            strip_trailing_punct if strip_trailing_punct is not None else settings.strip_trailing_punct
        ),
        strip_markdown=strip_markdown if strip_markdown is not None else settings.strip_markdown,
        strip_bracketed_notes=(
            strip_bracketed_notes if strip_bracketed_notes is not None else settings.strip_bracketed_notes
        ),
        min_cue_duration_ms=settings.min_cue_duration_ms,
        pad_start_ms=pad_start_ms if pad_start_ms is not None else settings.pad_start_ms,
        pad_end_ms=pad_end_ms if pad_end_ms is not None else settings.pad_end_ms,
        min_gap_ms=min_gap_ms if min_gap_ms is not None else settings.min_gap_ms,
        snap_edges=snap_edges if snap_edges is not None else settings.snap_edges,
    )

    worker.enqueue(task_id, align_req, work_dir)
    return {
        "status": "success",
        "code": 0,
        "message": "任务已入队",
        "data": {"task_id": task_id},
        "mode": mode,
    }


@router.get(
    "/{task_id}",
    summary="查询任务状态（简洁版）",
    response_model=AlignStatusResponse,
)
def get_align_status(
    request: Request,
    task_id: str = ApiPath(..., description="任务唯一 ID"),
) -> dict:
    job = request.app.state.worker.get_job(task_id)
    if job is None:
        raise HTTPException(status_code=404, detail="task not found")
    return {
        "task_id": job["task_id"],
        "mode": job["mode"],
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "error": job["error"],
    }


@router.get(
    "/{task_id}/result",
    summary="获取完整字幕文本、摘要指标与下载链接",
    response_model=AlignResultResponse,
)
def get_align_result(
    request: Request,
    task_id: str = ApiPath(..., description="任务唯一 ID"),
) -> dict:
    job = request.app.state.worker.get_job(task_id)
    if job is None:
        raise HTTPException(status_code=404, detail="task not found")
    if job["status"] != "done":
        return {
            "task_id": task_id,
            "mode": job["mode"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "error": job["error"],
        }

    srt_path = Path(job["work_dir"]) / "output.srt"
    srt_content = srt_path.read_text(encoding="utf-8") if srt_path.is_file() else None
    return {
        "task_id": task_id,
        "mode": job["mode"],
        "status": "done",
        "progress": 100.0,
        "message": job["message"],
        "summary": job["summary"],
        "srt_content": srt_content,
        "srt_url": f"/files/{task_id}/output.srt",
        "words_url": f"/files/{task_id}/words.json",
        "summary_url": f"/files/{task_id}/summary.json",
    }


@control_router.get(
    "/status/{task_id}",
    summary="查询任务实时进度",
    response_model=TaskStatusResponse,
)
def get_task_status(
    request: Request,
    task_id: str = ApiPath(..., description="任务唯一 ID"),
) -> dict:
    job = request.app.state.worker.get_job(task_id)
    if job is None:
        raise HTTPException(status_code=404, detail="task not found")
    done = job["queue_status"] == "completed"
    return {
        "status": job["queue_status"],
        "message": job["message"],
        "progress": job["progress"],
        "data": {
            "task_id": job["task_id"],
            "mode": job["mode"],
            "stage": job["stage"],
            "progress": job["progress"],
            "queue_position": job["queue_position"],
            "queue_size": job["queue_size"],
            "error": job["error"],
            "file_url": f"/files/{task_id}/output.srt" if done else None,
            "download_url": f"/files/{task_id}/output.srt" if done else None,
            "words_url": f"/files/{task_id}/words.json" if done else None,
            "summary_url": f"/files/{task_id}/summary.json" if done else None,
            "result_url": f"/v1/align/{task_id}/result" if done else None,
        },
    }


@control_router.post(
    "/cancel/{task_id}",
    summary="取消任务",
    response_model=StandardEnvelope,
)
def cancel_task(
    request: Request,
    task_id: str = ApiPath(..., description="待取消的 task_id"),
) -> dict:
    res = request.app.state.worker.cancel_job(task_id)
    if res is None:
        raise HTTPException(status_code=404, detail="task not found")
    return {"status": "success", "code": 0, "message": res["message"], "data": res}


@files_router.get(
    "/files/{task_id}/{filename}",
    summary="下载任务产物（output.srt / words.json / summary.json）",
)
def download_file(
    request: Request,
    task_id: str = ApiPath(...),
    filename: str = ApiPath(...),
) -> FileResponse:
    if filename not in ALLOWED_DOWNLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"不支持的文件名：{filename}")
    job = request.app.state.worker.get_job(task_id)
    if job is not None:
        target = Path(job["work_dir"]) / filename
    else:
        target = request.app.state.settings.subtitle_work_dir / task_id / filename
    if not target.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    media_type: Literal["text/plain; charset=utf-8", "application/json"] = (
        "text/plain; charset=utf-8" if filename.endswith(".srt") else "application/json"
    )
    return FileResponse(target, media_type=media_type, filename=filename)
