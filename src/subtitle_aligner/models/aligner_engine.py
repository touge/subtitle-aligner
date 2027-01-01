from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

from subtitle_aligner.exceptions import ModelLoadError
from subtitle_aligner.schemas import RawAlignedToken


def _resolve_torch_dtype(dtype_name: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_name, torch.bfloat16)


class ForcedAlignerEngine:
    """Qwen3-ForcedAligner-0.6B 非自回归字/词级时间戳对齐封装。"""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype_name = dtype

        try:
            import torch
            from qwen_asr import Qwen3ForcedAligner
        except ImportError as exc:
            raise ModelLoadError("未安装 qwen-asr，请先安装推理依赖。") from exc

        resolved = str(Path(model_id).resolve()) if Path(model_id).exists() else model_id
        self._torch = torch
        self._model = Qwen3ForcedAligner.from_pretrained(
            resolved,
            dtype=_resolve_torch_dtype(dtype),
            device_map=device,
        )

    def align(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        *,
        text: str,
        language: str = "Chinese",
    ) -> list[RawAlignedToken]:
        if not text.strip():
            return []

        results = self._model.align(
            audio=(np.ascontiguousarray(waveform, dtype=np.float32), int(sample_rate)),
            text=text,
            language=language,
        )
        if not results:
            return []

        # 兼容 qwen-asr 返回 list[list[ForcedAlignItem]] 或 list[ForcedAlignResult]
        first = results[0]
        items = getattr(first, "items", first)
        tokens: list[RawAlignedToken] = []
        for item in items:
            tok_text = str(getattr(item, "text", "") or "")
            start_sec = float(getattr(item, "start_time", 0.0))
            end_sec = float(getattr(item, "end_time", start_sec))
            tokens.append(
                RawAlignedToken(
                    text=tok_text,
                    start_sec=start_sec,
                    end_sec=end_sec,
                )
            )
        return tokens

    def unload(self) -> None:
        self._model = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
