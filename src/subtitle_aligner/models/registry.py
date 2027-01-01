from __future__ import annotations

import gc
import threading
import time
from typing import Any

from subtitle_aligner.settings import Settings
from subtitle_aligner.models.aligner_engine import ForcedAlignerEngine
from subtitle_aligner.models.asr_engine import AsrEngine
from subtitle_aligner.models.vad_engine import SileroVadEngine


class ModelRegistry:
    """统一管理 VAD / ASR / ForcedAligner 生命周期：懒加载、分时复用、空闲 TTL 自动卸载。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.low_vram_mode = settings.low_vram_mode
        self._lock = threading.RLock()
        self._vad: SileroVadEngine | None = None
        self._asr: AsrEngine | None = None
        self._aligner: ForcedAlignerEngine | None = None
        self._last_used_ts: float = time.monotonic()
        self._idle_timer: threading.Timer | None = None

    def _touch(self) -> None:
        self._last_used_ts = time.monotonic()
        self._schedule_idle_unload()

    def _schedule_idle_unload(self) -> None:
        ttl = self.settings.model_idle_ttl_seconds
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        if ttl <= 0:
            return
        timer = threading.Timer(ttl, self._idle_check)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _idle_check(self) -> None:
        with self._lock:
            if time.monotonic() - self._last_used_ts >= self.settings.model_idle_ttl_seconds:
                self.unload_all_models()

    def get_vad(self) -> SileroVadEngine:
        with self._lock:
            if self._vad is None:
                self._vad = SileroVadEngine()
            self._touch()
            return self._vad

    def get_asr(self) -> AsrEngine:
        with self._lock:
            if self._asr is None:
                if self.low_vram_mode and self._aligner is not None:
                    self.unload_aligner()
                self._asr = AsrEngine(
                    model_id=self.settings.asr_model_id,
                    device=self.settings.model_device,
                    dtype=self.settings.model_dtype,
                )
            self._touch()
            return self._asr

    def get_aligner(self) -> ForcedAlignerEngine:
        with self._lock:
            if self._aligner is None:
                if self.low_vram_mode and self._asr is not None:
                    self.unload_asr()
                self._aligner = ForcedAlignerEngine(
                    model_id=self.settings.aligner_model_id,
                    device=self.settings.model_device,
                    dtype=self.settings.model_dtype,
                )
            self._touch()
            return self._aligner

    def unload_asr(self) -> None:
        with self._lock:
            if self._asr is not None:
                self._asr.unload()
                self._asr = None

    def unload_aligner(self) -> None:
        with self._lock:
            if self._aligner is not None:
                self._aligner.unload()
                self._aligner = None

    def unload_all_models(self) -> None:
        with self._lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            if self._vad is not None:
                self._vad.unload()
                self._vad = None
            if self._asr is not None:
                self._asr.unload()
                self._asr = None
            if self._aligner is not None:
                self._aligner.unload()
                self._aligner = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def loaded_model_names(self) -> dict[str, str]:
        with self._lock:
            loaded: dict[str, str] = {}
            if self._vad is not None:
                loaded["vad"] = "silero-vad"
            if self._asr is not None:
                loaded["asr"] = self.settings.asr_model_id
            if self._aligner is not None:
                loaded["aligner"] = self.settings.aligner_model_id
            return loaded

    def status(self) -> dict[str, Any]:
        vram: dict[str, float] | None = None
        try:
            import torch

            if torch.cuda.is_available():
                vram = {
                    "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
                    "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
                    "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                }
        except Exception:
            vram = None
        return {
            "loaded_models": self.loaded_model_names(),
            "low_vram_mode": self.low_vram_mode,
            "vram": vram,
        }
