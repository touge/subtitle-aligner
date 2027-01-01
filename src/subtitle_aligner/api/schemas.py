from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class StandardEnvelope(BaseModel):
    status: str = "success"
    code: int = 0
    message: str = "ok"
    data: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    ok: bool = True
    service: str = "subtitle-aligner"
    vram_idle: bool
    active_task_id: str | None = None
    queue_size: int
    loaded_models: dict[str, str] = Field(default_factory=dict)
    vram: dict[str, float] | None = None


class AlignSubmitResponse(BaseModel):
    status: str = "success"
    code: int = 0
    message: str = "任务已入队"
    data: dict[str, str]
    mode: str


class UploadResponse(BaseModel):
    status: str = "success"
    code: int = 0
    message: str = "上传完成"
    data: dict[str, Any]


class AlignStatusResponse(BaseModel):
    task_id: str
    mode: str
    status: str
    progress: float
    message: str
    error: dict[str, Any] | None = None


class AlignResultResponse(BaseModel):
    task_id: str
    mode: str
    status: str
    progress: float
    message: str
    summary: dict[str, Any] | None = None
    srt_content: str | None = None
    srt_url: str | None = None
    words_url: str | None = None
    summary_url: str | None = None
    error: dict[str, Any] | None = None


class TaskStatusData(BaseModel):
    task_id: str
    mode: str
    stage: str
    progress: float
    queue_position: int
    queue_size: int
    error: dict[str, Any] | None = None
    file_url: str | None = None
    download_url: str | None = None
    words_url: str | None = None
    summary_url: str | None = None
    result_url: str | None = None


class TaskStatusResponse(BaseModel):
    status: str
    message: str
    progress: float
    data: TaskStatusData
