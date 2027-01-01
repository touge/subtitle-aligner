from __future__ import annotations

import gc
import threading
from pathlib import Path

import numpy as np

from subtitle_aligner.exceptions import ModelLoadError, TaskCancelledError


def _resolve_torch_dtype(dtype_name: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_name, torch.bfloat16)


class AsrEngine:
    """Qwen3-ASR 推理封装（默认 transformers/qwen-asr 路径，Windows/Linux 通用）。"""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_new_tokens: int = 2048,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype_name = dtype
        self.max_new_tokens = max_new_tokens

        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise ModelLoadError("未安装 qwen-asr，请先安装推理依赖。") from exc

        resolved = str(Path(model_id).resolve()) if Path(model_id).exists() else model_id
        self._torch = torch
        self._model = Qwen3ASRModel.from_pretrained(
            resolved,
            dtype=_resolve_torch_dtype(dtype),
            device_map=device,
            max_new_tokens=max_new_tokens,
        )

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str | None = "Chinese",
        cancel_event: threading.Event | None = None,
    ) -> str:
        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelledError("任务已被用户取消。")

        # qwen-asr 支持 (np.ndarray, sr) 元组直接输入，零磁盘 I/O
        lang_arg = language if language and language.lower() != "auto" else None
        results = self._model.transcribe(
            audio=(np.ascontiguousarray(waveform, dtype=np.float32), int(sample_rate)),
            language=lang_arg,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelledError("任务已被用户取消。")

        if not results:
            return ""
        first = results[0]
        if isinstance(first, str):
            return first.strip()
        return str(getattr(first, "text", "") or "").strip()

    def unload(self) -> None:
        self._model = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
