from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AudioChunk:
    """长音频切分后的物理切片（时间基准严格对应原始输入音频绝对秒数）。"""

    chunk_index: int
    start_sec: float          # 归属逻辑起点（绝对时间）
    end_sec: float            # 归属逻辑终点（绝对时间）
    pad_start_sec: float      # 含微重叠的物理切片起点
    pad_end_sec: float        # 含微重叠的物理切片终点
    waveform: np.ndarray      # waveform[pad_start:pad_end]
    forced_cut: bool = False  # 是否在无明显静音缝处兜底切分

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def _find_energy_valley(
    waveform: np.ndarray,
    sr: int,
    win_start_sec: float,
    win_end_sec: float,
    frame_ms: int = 50,
) -> float:
    """当目标窗口内无明显静音缝时，退化到 RMS 能量最低点切分。"""
    s_idx = max(0, int(win_start_sec * sr))
    e_idx = min(waveform.shape[0], int(win_end_sec * sr))
    frame_len = max(1, int(sr * frame_ms / 1000))
    if e_idx - s_idx <= frame_len:
        return (win_start_sec + win_end_sec) * 0.5

    segment = waveform[s_idx:e_idx]
    n_frames = segment.shape[0] // frame_len
    trimmed = segment[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    min_frame = int(np.argmin(rms))
    cut_sample = s_idx + min_frame * frame_len + frame_len // 2
    return float(cut_sample) / float(sr)


def build_audio_chunks(
    waveform: np.ndarray,
    sample_rate: int,
    speech_segments: list[tuple[float, float]],
    *,
    target_chunk_sec: float = 210.0,
    min_chunk_sec: float = 120.0,
    max_chunk_sec: float = 260.0,
    min_silence_sec: float = 0.30,
    overlap_pad_sec: float = 0.0,
) -> list[AudioChunk]:
    """根据 VAD 语音段列表计算静音缝切点，切出 2~4.3 分钟安全切片。"""
    total_sec = float(waveform.shape[0]) / float(sample_rate)
    if total_sec <= max_chunk_sec:
        return [
            AudioChunk(
                chunk_index=0,
                start_sec=0.0,
                end_sec=total_sec,
                pad_start_sec=0.0,
                pad_end_sec=total_sec,
                waveform=waveform,
                forced_cut=False,
            )
        ]

    # 由语音区间推导静音缝：(gap_start, gap_end, gap_duration)
    sorted_segs = sorted(
        [(max(0.0, s), min(total_sec, e)) for s, e in speech_segments if e > s],
        key=lambda x: x[0],
    )
    silence_gaps: list[tuple[float, float, float]] = []
    cursor = 0.0
    for s, e in sorted_segs:
        if s - cursor >= min_silence_sec:
            silence_gaps.append((cursor, s, s - cursor))
        if e > cursor:
            cursor = e
    if total_sec - cursor >= min_silence_sec:
        silence_gaps.append((cursor, total_sec, total_sec - cursor))

    cuts: list[tuple[float, bool]] = [(0.0, False)]
    curr_start = 0.0

    while total_sec - curr_start > max_chunk_sec:
        win_lo = curr_start + min_chunk_sec
        win_hi = min(total_sec - 1.0, curr_start + max_chunk_sec)
        preferred = curr_start + target_chunk_sec

        # 收集窗口内所有可用静音缝，优先选「时长长且贴近 target」的静音缝中点
        candidates: list[tuple[float, float]] = []  # (score, cut_mid)
        for gs, ge, gd in silence_gaps:
            mid = (gs + ge) * 0.5
            if win_lo <= mid <= win_hi:
                # 静音长度权重为主，贴近目标时长为辅
                dist_penalty = abs(mid - preferred) / max(1.0, max_chunk_sec - min_chunk_sec)
                score = gd * 2.0 - dist_penalty * 0.4
                candidates.append((score, mid))

        if candidates:
            _, best_cut = max(candidates, key=lambda x: x[0])
            cuts.append((best_cut, False))
            curr_start = best_cut
        else:
            valley_cut = _find_energy_valley(waveform, sample_rate, win_lo, win_hi)
            cuts.append((valley_cut, True))
            curr_start = valley_cut

    cuts.append((total_sec, False))

    chunks: list[AudioChunk] = []
    for idx in range(len(cuts) - 1):
        start_sec, forced_start = cuts[idx]
        end_sec, _ = cuts[idx + 1]
        pad_start = max(0.0, start_sec - overlap_pad_sec) if idx > 0 else 0.0
        pad_end = min(total_sec, end_sec + overlap_pad_sec) if idx + 1 < len(cuts) - 1 else total_sec
        s_sample = max(0, int(round(pad_start * sample_rate)))
        e_sample = min(waveform.shape[0], int(round(pad_end * sample_rate)))
        chunks.append(
            AudioChunk(
                chunk_index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                pad_start_sec=pad_start,
                pad_end_sec=pad_end,
                waveform=waveform[s_sample:e_sample],
                forced_cut=forced_start,
            )
        )
    return chunks
