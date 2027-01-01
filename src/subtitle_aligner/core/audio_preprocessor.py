from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from subtitle_aligner.exceptions import AudioFormatError


@dataclass(frozen=True)
class PreparedAudio:
    """零漂移归一化后的共享音频载荷。"""

    path: Path
    waveform: np.ndarray  # float32 mono, shape (N,)
    sample_rate: int
    orig_sample_rate: int
    audio_duration_sec: float


def _resample_linear_or_librosa(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return waveform.astype(np.float32, copy=False)
    try:
        import librosa

        return librosa.resample(waveform, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    except ImportError:
        # 纯 NumPy 线性重采样兜底（不改变总时长比例）
        ratio = target_sr / float(orig_sr)
        out_len = max(1, int(round(waveform.shape[0] * ratio)))
        old_idx = np.linspace(0.0, 1.0, num=waveform.shape[0], endpoint=True)
        new_idx = np.linspace(0.0, 1.0, num=out_len, endpoint=True)
        return np.interp(new_idx, old_idx, waveform).astype(np.float32)


def _decode_with_ffmpeg(audio_path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AudioFormatError(
            f"无法读取音频 {audio_path}，且未在 PATH 中找到 ffmpeg。"
        )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-c:a",
            "pcm_f32le",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AudioFormatError(
                f"ffmpeg 解码失败: {audio_path}",
                details={"stderr": proc.stderr[-1000:]},
            )
        data, sr = sf.read(str(tmp_path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data.astype(np.float32, copy=False), int(sr)
    finally:
        tmp_path.unlink(missing_ok=True)


def preprocess_audio(audio_path: str | Path, target_sr: int = 16000) -> PreparedAudio:
    """读取并归一化为 16kHz 单声道 float32 波形。

    硬约束：绝不做首尾静音裁剪或变速，确保第 k 个采样点严格对应 k / target_sr 秒。
    """
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        raise AudioFormatError(f"音频文件不存在: {path}")

    try:
        info = sf.info(str(path))
        orig_sr = int(info.samplerate)
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        audio_duration_sec = float(info.frames) / float(orig_sr) if orig_sr > 0 else 0.0
        waveform = _resample_linear_or_librosa(data, int(sr), target_sr)
    except Exception:
        waveform, sr = _decode_with_ffmpeg(path, target_sr)
        orig_sr = sr
        audio_duration_sec = float(waveform.shape[0]) / float(sr) if sr > 0 else 0.0

    if waveform.size == 0 or audio_duration_sec <= 0.0:
        raise AudioFormatError(f"音频文件为空或时长为 0: {path}")

    return PreparedAudio(
        path=path,
        waveform=np.ascontiguousarray(waveform, dtype=np.float32),
        sample_rate=target_sr,
        orig_sample_rate=orig_sr,
        audio_duration_sec=audio_duration_sec,
    )
