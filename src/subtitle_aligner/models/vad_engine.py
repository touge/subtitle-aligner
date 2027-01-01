from __future__ import annotations

import numpy as np

from subtitle_aligner.exceptions import ModelLoadError


class SileroVadEngine:
    """Silero VAD v5 纯 CPU 语音活动检测封装。"""

    def __init__(self) -> None:
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
        except ImportError as exc:
            raise ModelLoadError("未安装 silero-vad，请执行 pip install silero-vad。") from exc

        self._get_speech_timestamps = get_speech_timestamps
        self._model = load_silero_vad()

    def detect_speech_segments(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        *,
        min_silence_duration_ms: int = 300,
        min_speech_duration_ms: int = 150,
    ) -> list[tuple[float, float]]:
        import torch

        wav_tensor = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
        raw_ts = self._get_speech_timestamps(
            wav_tensor,
            self._model,
            sampling_rate=sample_rate,
            min_silence_duration_ms=min_silence_duration_ms,
            min_speech_duration_ms=min_speech_duration_ms,
            return_seconds=True,
        )
        return [(float(seg["start"]), float(seg["end"])) for seg in raw_ts]

    def unload(self) -> None:
        self._model = None
