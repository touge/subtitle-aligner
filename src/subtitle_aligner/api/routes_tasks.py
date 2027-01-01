"""API v1：字幕生成与强制对齐任务路由。"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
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
    UploadResponse,
)
from subtitle_aligner.api.security import verify_media_token, verify_token
from subtitle_aligner.schemas import AlignRequest, SubtitleMode

ALLOWED_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma")
ALLOWED_DOWNLOAD_FILES = {"output.srt", "words.json", "summary.json"}
_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# 版本化业务路由：/v1/...
router = APIRouter(prefix="/v1", tags=["字幕对齐 v1"], dependencies=[Depends(verify_token)])

# 根路径调度路由：/status/{task_id}、/cancel/{task_id}
control_router = APIRouter(tags=["字幕对齐 v1"], dependencies=[Depends(verify_token)])

# 文件下载路由（额外允许 ?token= 查询参数）
files_router = APIRouter(tags=["产物下载"], dependencies=[Depends(verify_media_token)])


def _read_uploaded_text(upload: UploadFile) -> str:
    raw = upload.file.read()
    return raw.decode("utf-8-sig", errors="replace")


def _validate_task_id(task_id: str) -> str:
    tid = task_id.strip()
    if not _SAFE_TASK_ID_RE.match(tid):
        raise HTTPException(status_code=400, detail=f"非法的 task_id 格式：{task_id!r}（仅允许字母/数字/_/-，最长 64 位）")
    return tid


def _ensure_not_running(worker, task_id: str) -> None:
    existing = worker.get_job(task_id)
    if existing is not None and existing["status"] in {"queued", "running", "cancelling"}:
        raise HTTPException(
            status_code=409,
            detail=f"任务 {task_id} 当前状态为 {existing['status']}，不可覆盖或重复提交",
        )


def _write_upload_atomic(target: Path, upload: UploadFile) -> None:
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(upload.file, f, length=8 * 1024 * 1024)
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_upload_meta(work_dir: Path) -> dict:
    meta_path = work_dir / "upload_meta.json"
    if meta_path.is_file():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _find_uploaded_audio(work_dir: Path, meta: dict) -> Path | None:
    recorded = meta.get("audio_filename")
    if recorded:
        cand = work_dir / recorded
        if cand.is_file():
            return cand
    for ext in ALLOWED_AUDIO_EXTS:
        cand = work_dir / f"input{ext}"
        if cand.is_file():
            return cand
    return None


@router.post(
    "/upload",
    summary="预上传任务文件（返回 task_id，零排队、零显存）",
    response_model=UploadResponse,
    description=(
        "支持一次上传 `audio` + `script`（或 `srt`），也支持携带同一个 `task_id` 分步补传。\n\n"
        "- 不传 `task_id` 时由本服务生成 12 位随机 ID；\n"
        "- 文件直接落盘到 `tasks/<task_id>/`，后续调用 `POST /v1/align` 只需传同一个 `task_id`。"
    ),
)
def upload_task_files(
    request: Request,
    task_id: str | None = Form(default=None, description="可选自定义 task_id（不传则自动生成；可分步上传至同一目录）"),
    audio: UploadFile | None = File(default=None, description="音频文件（wav/mp3/flac/m4a/ogg 等）"),
    script: UploadFile | None = File(default=None, description="align 模式原稿文件（.txt / .md）"),
    script_text: str | None = Form(default=None, description="align 模式原稿纯文本"),
    srt: UploadFile | None = File(default=None, description="realign_srt 模式旧 SRT 文件"),
) -> dict:
    settings = request.app.state.settings
    worker = request.app.state.worker

    if audio is None and script is None and srt is None and not (script_text and script_text.strip()):
        raise HTTPException(status_code=400, detail="请至少上传 audio、script、script_text 或 srt 中的一项")

    if audio is not None:
        ext = os.path.splitext(audio.filename or "")[1].lower()
        if ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的音频后缀 '{ext or '(无后缀)'}'，支持：{', '.join(ALLOWED_AUDIO_EXTS)}",
            )

    resolved_tid = _validate_task_id(task_id) if (task_id and task_id.strip()) else uuid.uuid4().hex[:12]
    _ensure_not_running(worker, resolved_tid)

    work_dir = settings.subtitle_work_dir / resolved_tid
    work_dir.mkdir(parents=True, exist_ok=True)
    meta = _load_upload_meta(work_dir)
    meta.setdefault("task_id", resolved_tid)
    meta.setdefault("created_at", time.time())
    files_meta: dict[str, str] = dict(meta.get("files") or {})

    if audio is not None:
        ext = os.path.splitext(audio.filename or "")[1].lower()
        audio_name = f"input{ext}"
        _write_upload_atomic(work_dir / audio_name, audio)
        meta["audio_filename"] = audio_name
        meta["audio_original_name"] = audio.filename or audio_name
        files_meta["audio"] = audio_name

    if script is not None:
        text = _read_uploaded_text(script)
        (work_dir / "input_script.txt").write_text(text, encoding="utf-8")
        meta["script_filename"] = "input_script.txt"
        meta["script_original_name"] = script.filename or "input_script.txt"
        files_meta["script"] = "input_script.txt"
    elif script_text is not None and script_text.strip():
        (work_dir / "input_script.txt").write_text(script_text, encoding="utf-8")
        meta["script_filename"] = "input_script.txt"
        files_meta["script"] = "input_script.txt"

    if srt is not None:
        srt_content = _read_uploaded_text(srt)
        (work_dir / "input.srt").write_text(srt_content, encoding="utf-8")
        meta["srt_filename"] = "input.srt"
        meta["srt_original_name"] = srt.filename or "input.srt"
        files_meta["srt"] = "input.srt"

    meta["files"] = files_meta
    meta["updated_at"] = time.time()
    (work_dir / "upload_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "status": "success",
        "code": 0,
        "message": "上传完成",
        "data": {
            "task_id": resolved_tid,
            "files": files_meta,
            "has_audio": _find_uploaded_audio(work_dir, meta) is not None,
            "has_script": (work_dir / "input_script.txt").is_file(),
            "has_srt": (work_dir / "input.srt").is_file(),
        },
    }


@router.post(
    "/align",
    summary="提交字幕生成 / 强制对齐任务",
    response_model=AlignSubmitResponse,
    description=(
        "支持三种显式模式：`align`（原稿强制对齐）、`realign_srt`（旧 SRT 重对齐）、`transcribe`（无稿纯识别+对齐）。\n\n"
        "- **推荐两步式**：先调 `POST /v1/upload` 上传文件拿到 `task_id`，此处只需传 `task_id` 与参数；\n"
        "- **兼容直传/本地路径**：不传 `task_id` 时也可直接上传 `audio`/`script`/`srt` 或传同机 `audio_path`。"
    ),
)
def submit_align_task(
    request: Request,
    task_id: str | None = Form(default=None, description="可选：复用 POST /v1/upload 返回的 task_id"),
    mode: SubtitleMode = Form(default="align", description="工作模式：align | realign_srt | transcribe"),
    audio: UploadFile | None = File(default=None, description="上传音频文件（未传 task_id 时与 audio_path 二选一）"),
    audio_path: str | None = Form(default=None, description="同机音频绝对路径（兼容 CLI/本机调试）"),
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

    reusing_task = bool(task_id and task_id.strip())
    if reusing_task:
        resolved_tid = _validate_task_id(task_id or "")
        _ensure_not_running(worker, resolved_tid)
        work_dir = settings.subtitle_work_dir / resolved_tid
        if not work_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"task_id 不存在或尚未上传文件：{resolved_tid}")
        meta = _load_upload_meta(work_dir)
    else:
        resolved_tid = uuid.uuid4().hex[:12]
        work_dir = settings.subtitle_work_dir / resolved_tid
        meta = {}

    # 1. 解析音频（本次上传 > audio_path > 已预上传的 input.*）
    existing_audio = _find_uploaded_audio(work_dir, meta) if reusing_task else None
    if audio is None and not (audio_path and os.path.isfile(audio_path)) and existing_audio is None:
        raise HTTPException(status_code=400, detail="请先通过 /v1/upload 上传音频，或在此接口提供 audio / audio_path")

    audio_ext = ""
    if audio is not None:
        audio_ext = os.path.splitext(audio.filename or "")[1].lower()
        if audio_ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的音频后缀 '{audio_ext or '(无后缀)'}'，支持：{', '.join(ALLOWED_AUDIO_EXTS)}",
            )
    elif audio_path:
        audio_ext = os.path.splitext(audio_path)[1].lower()
        if audio_ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的音频后缀 '{audio_ext or '(无后缀)'}'，支持：{', '.join(ALLOWED_AUDIO_EXTS)}",
            )

    # 2. 解析原稿 / 旧 SRT（本次参数 > 任务目录中已预上传的文件）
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
        elif reusing_task and (work_dir / "input_script.txt").is_file():
            resolved_script = (work_dir / "input_script.txt").read_text(encoding="utf-8-sig")
        if not (resolved_script and resolved_script.strip()):
            raise HTTPException(status_code=400, detail="align 模式必须提供 script、script_text、script_path 或预上传原稿")

    resolved_srt: str | None = None
    if mode == "realign_srt":
        if srt is not None:
            resolved_srt = _read_uploaded_text(srt)
        elif srt_path:
            if not os.path.isfile(srt_path):
                raise HTTPException(status_code=400, detail=f"指定的 srt_path 不存在：{srt_path}")
            resolved_srt = Path(srt_path).read_text(encoding="utf-8-sig")
        elif reusing_task and (work_dir / "input.srt").is_file():
            resolved_srt = (work_dir / "input.srt").read_text(encoding="utf-8-sig")
        if not (resolved_srt and resolved_srt.strip()):
            raise HTTPException(status_code=400, detail="realign_srt 模式必须提供 srt、srt_path 或预上传旧 SRT")

    # 3. 落盘本次新增输入与 request.json 快照（预上传模式原地复用，零拷贝）
    work_dir.mkdir(parents=True, exist_ok=True)
    if audio is not None:
        in_audio = work_dir / f"input{audio_ext}"
        _write_upload_atomic(in_audio, audio)
        audio_source = "upload"
    elif audio_path:
        src_audio = Path(audio_path).resolve()
        in_audio = src_audio
        audio_source = "local_path"
        link_target = work_dir / f"input{audio_ext}"
        try:
            if link_target.exists():
                link_target.unlink()
            os.link(src_audio, link_target)
            in_audio = link_target
            audio_source = "hardlink"
        except OSError:
            pass
    else:
        assert existing_audio is not None
        in_audio = existing_audio
        audio_source = "pre_uploaded"

    if resolved_script is not None and (script is not None or (script_text and script_text.strip()) or script_path):
        (work_dir / "input_script.txt").write_text(resolved_script, encoding="utf-8")
    if resolved_srt is not None and (srt is not None or srt_path):
        (work_dir / "input.srt").write_text(resolved_srt, encoding="utf-8")

    # 若是重跑已失败任务，清掉旧 error.json 避免误导排查
    (work_dir / "error.json").unlink(missing_ok=True)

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

    request_snapshot = {
        "task_id": resolved_tid,
        "mode": mode,
        "audio_source": audio_source,
        "original_audio_path": str(Path(audio_path).resolve()) if audio_path else None,
        "original_script_path": str(Path(script_path).resolve()) if script_path else None,
        "original_srt_path": str(Path(srt_path).resolve()) if srt_path else None,
        "saved_audio": str(in_audio),
        "saved_script": str(work_dir / "input_script.txt") if resolved_script is not None else None,
        "saved_srt": str(work_dir / "input.srt") if resolved_srt is not None else None,
        "params": align_req.model_dump(exclude={"audio_path", "script_text", "srt_text"}),
    }
    (work_dir / "request.json").write_text(
        json.dumps(request_snapshot, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    worker.enqueue(resolved_tid, align_req, work_dir)
    return {
        "status": "success",
        "code": 0,
        "message": "任务已入队",
        "data": {"task_id": resolved_tid},
        "mode": mode,
    }


@router.get(
    "/align/{task_id}",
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
    "/align/{task_id}/result",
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
