from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from subtitle_aligner.schemas import TaskStatus


@dataclass
class TaskRecord:
    task_id: str
    status: TaskStatus = "queued"
    progress: float = 0.0
    message: str = "等待排队执行"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    work_dir: Path | None = None
    summary: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


class TaskStore:
    """本地任务状态与取消信号表（Milestone 3 HTTP 服务基础）。"""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tasks: dict[str, TaskRecord] = {}

    def create(self) -> TaskRecord:
        task_id = uuid.uuid4().hex[:12]
        work_dir = self.root_dir / task_id
        work_dir.mkdir(parents=True, exist_ok=True)
        rec = TaskRecord(task_id=task_id, work_dir=work_dir)
        with self._lock:
            self._tasks[task_id] = rec
        return rec

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            return self._tasks.get(task_id)

    def update(self, task_id: str, **kwargs: Any) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return
            for k, v in kwargs.items():
                setattr(rec, k, v)
            rec.updated_at = time.time()

    def request_cancel(self, task_id: str) -> bool:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return False
            rec.cancel_event.set()
            if rec.status in {"queued", "running"}:
                rec.status = "cancelling"
                rec.message = "正在中止任务..."
                rec.updated_at = time.time()
            return True
