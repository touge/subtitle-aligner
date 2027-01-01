from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path


def cleanup_expired_dirs(root_dir: Path, ttl_hours: int) -> int:
    """清理超过 ttl_hours 的任务产物目录。"""
    if not root_dir.exists() or ttl_hours <= 0:
        return 0
    cutoff = time.time() - ttl_hours * 3600.0
    removed = 0
    for child in root_dir.iterdir():
        if child.is_dir() and child.stat().st_mtime < cutoff:
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    return removed


def start_cleanup_thread(
    root_dir: Path,
    ttl_hours: int,
    interval_sec: int = 3600,
    stop_event: threading.Event | None = None,
) -> threading.Thread:
    stop = stop_event or threading.Event()

    def _loop() -> None:
        while not stop.wait(interval_sec):
            cleanup_expired_dirs(root_dir, ttl_hours)

    th = threading.Thread(target=_loop, daemon=True, name="subtitle-cleanup")
    th.start()
    return th
