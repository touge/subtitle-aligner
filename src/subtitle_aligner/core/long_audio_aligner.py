from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from subtitle_aligner.core.audio_preprocessor import PreparedAudio
from subtitle_aligner.core.script_matcher import match_head_anchors_to_chunks
from subtitle_aligner.core.text_normalizer import NormalizedTextMap
from subtitle_aligner.core.vad_chunker import AudioChunk, build_audio_chunks
from subtitle_aligner.exceptions import TaskCancelledError
from subtitle_aligner.models.registry import ModelRegistry
from subtitle_aligner.schemas import AlignmentWarning, RawAlignedToken

ProgressCallback = Callable[[float, str], None]


@dataclass
class LongAlignmentOutput:
    raw_tokens: list[RawAlignedToken]
    chunk_count: int
    forced_cut_count: int
    asr_mean_similarity: float | None
    warnings: list[AlignmentWarning]


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TaskCancelledError("任务已被用户取消。")


def extract_chunk_head_speech(
    chunk: AudioChunk,
    sample_rate: int,
    speech_segments: list[tuple[float, float]],
    *,
    head_window_sec: float = 20.0,
    pre_roll_sec: float = 0.2,
):
    """按 VAD 语音段跳过块首纯静音/纯音乐间奏，截取首个开口后的 head_window_sec 音频作为锚点。"""
    anchor_start_sec = chunk.pad_start_sec
    for seg_s, seg_e in speech_segments:
        if seg_e <= chunk.start_sec:
            continue
        if seg_s >= chunk.end_sec:
            break
        # 找到块内第一段有效人声，向前留 0.2s 起音缓冲
        first_speech = max(chunk.start_sec, seg_s)
        anchor_start_sec = max(chunk.pad_start_sec, first_speech - pre_roll_sec)
        break

    rel_start_sec = max(0.0, anchor_start_sec - chunk.pad_start_sec)
    rel_end_sec = rel_start_sec + head_window_sec
    s_idx = int(round(rel_start_sec * sample_rate))
    e_idx = min(chunk.waveform.shape[0], int(round(rel_end_sec * sample_rate)))
    if s_idx >= chunk.waveform.shape[0] or e_idx <= s_idx:
        return chunk.waveform[: min(chunk.waveform.shape[0], int(round(head_window_sec * sample_rate)))]
    return chunk.waveform[s_idx:e_idx]


def align_short_or_long_with_script(
    audio: PreparedAudio,
    tmap: NormalizedTextMap,
    registry: ModelRegistry,
    *,
    language: str,
    short_direct_limit_sec: float,
    chunk_target_sec: float,
    chunk_min_sec: float,
    chunk_max_sec: float,
    min_silence_sec: float,
    chunk_overlap_pad_sec: float,
    min_global_similarity: float,
    low_chunk_similarity_warn: float,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> LongAlignmentOutput:
    """短音频直连 Aligner；长音频经 VAD 切块 + 粗 ASR 锚定 + 单调匹配 + 逐块 Aligner。"""
    _check_cancel(cancel_event)

    if audio.audio_duration_sec <= short_direct_limit_sec:
        if on_progress:
            on_progress(35.0, "正在执行短音频单块强制对齐...")
        aligner = registry.get_aligner()
        tokens = aligner.align(
            waveform=audio.waveform,
            sample_rate=audio.sample_rate,
            text=tmap.spoken_text,
            language=language,
        )
        _check_cancel(cancel_event)
        return LongAlignmentOutput(
            raw_tokens=tokens,
            chunk_count=1,
            forced_cut_count=0,
            asr_mean_similarity=None,
            warnings=[],
        )

    # 长音频路径：Stage 3.1 VAD 静音缝切块
    if on_progress:
        on_progress(10.0, "正在运行 Silero VAD 检测静音缝并切分长音频...")
    vad = registry.get_vad()
    speech_segments = vad.detect_speech_segments(audio.waveform, sample_rate=audio.sample_rate)
    chunks = build_audio_chunks(
        audio.waveform,
        audio.sample_rate,
        speech_segments,
        target_chunk_sec=chunk_target_sec,
        min_chunk_sec=chunk_min_sec,
        max_chunk_sec=chunk_max_sec,
        min_silence_sec=min_silence_sec,
        overlap_pad_sec=chunk_overlap_pad_sec,
    )
    warnings: list[AlignmentWarning] = []
    forced_cut_count = sum(1 for c in chunks if c.forced_cut)
    for c in chunks:
        if c.forced_cut:
            warnings.append(
                AlignmentWarning(
                    chunk_index=c.chunk_index,
                    start_sec=round(c.start_sec, 3),
                    end_sec=round(c.end_sec, 3),
                    code="FORCED_NON_SILENCE_CUT",
                    message="窗口内未检测到足够长的静音缝，已退化到能量最低谷切分。",
                )
            )

    # Stage 3.2 仅扫每块首个开口后的 20 秒作为精确锚点（跳过块首纯静音/音乐，避免尾部截断 + 提速 ~3x）
    asr = registry.get_asr()
    chunk_head_asr_texts: list[str] = []
    for idx, c in enumerate(chunks):
        _check_cancel(cancel_event)
        if on_progress:
            pct = 15.0 + 30.0 * (idx / max(1, len(chunks)))
            on_progress(pct, f"锚点定位扫描 {idx + 1}/{len(chunks)}...")
        head_wav = extract_chunk_head_speech(c, audio.sample_rate, speech_segments, head_window_sec=20.0)
        text = asr.transcribe(
            waveform=head_wav,
            sample_rate=audio.sample_rate,
            language=language,
            cancel_event=cancel_event,
        )
        chunk_head_asr_texts.append(text)

    if registry.low_vram_mode:
        registry.unload_asr()

    # Stage 3.3 基于分块开头锚点精确切分原稿 + Fail-Fast 失配校验
    if on_progress:
        on_progress(48.0, "正在执行原稿单调锚点切分...")
    match_report = match_head_anchors_to_chunks(
        tmap=tmap,
        chunk_head_asr_texts=chunk_head_asr_texts,
        chunk_durations=[c.duration_sec for c in chunks],
        language=language,
        min_global_similarity=min_global_similarity,
        low_chunk_similarity_warn=low_chunk_similarity_warn,
    )
    warnings.extend(match_report.warnings)

    # Stage 3.4 逐块强制对齐并叠加物理起点偏移 pad_start_sec
    aligner = registry.get_aligner()
    merged_tokens: list[RawAlignedToken] = []
    for idx, (chunk, cmatch) in enumerate(zip(chunks, match_report.matches)):
        _check_cancel(cancel_event)
        if on_progress:
            pct = 50.0 + 40.0 * (idx / max(1, len(chunks)))
            on_progress(pct, f"强制对齐分块 {idx + 1}/{len(chunks)}...")
        if not cmatch.spoken_text.strip():
            continue
        local_tokens = aligner.align(
            waveform=chunk.waveform,
            sample_rate=audio.sample_rate,
            text=cmatch.spoken_text,
            language=language,
        )
        offset = chunk.pad_start_sec
        for tok in local_tokens:
            merged_tokens.append(
                RawAlignedToken(
                    text=tok.text,
                    start_sec=tok.start_sec + offset,
                    end_sec=tok.end_sec + offset,
                )
            )

    return LongAlignmentOutput(
        raw_tokens=merged_tokens,
        chunk_count=len(chunks),
        forced_cut_count=forced_cut_count,
        asr_mean_similarity=match_report.mean_similarity,
        warnings=warnings,
    )


def transcribe_and_align_single_pass(
    audio: PreparedAudio,
    registry: ModelRegistry,
    *,
    language: str,
    short_direct_limit_sec: float,
    chunk_target_sec: float,
    chunk_min_sec: float,
    chunk_max_sec: float,
    min_silence_sec: float,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[str, LongAlignmentOutput]:
    """无稿模式单遍切块流水线：VAD 切块 -> 每块 ASR -> 直接复用识别文本对齐，杜绝双跑 ASR。"""
    _check_cancel(cancel_event)

    # 无稿模式单块压在 <=95s，配合 max_new_tokens=2048 彻底规避长切片尾部截断
    transcribe_max_sec = min(chunk_max_sec, 95.0)
    transcribe_target_sec = min(chunk_target_sec, 75.0)
    transcribe_min_sec = min(chunk_min_sec, 45.0)

    if audio.audio_duration_sec <= transcribe_max_sec:
        chunks = build_audio_chunks(
            audio.waveform,
            audio.sample_rate,
            speech_segments=[(0.0, audio.audio_duration_sec)],
            target_chunk_sec=transcribe_max_sec,
            min_chunk_sec=transcribe_max_sec,
            max_chunk_sec=transcribe_max_sec + 10.0,
            min_silence_sec=min_silence_sec,
        )
    else:
        if on_progress:
            on_progress(10.0, "正在运行 Silero VAD 切分无稿长音频...")
        vad = registry.get_vad()
        speech_segments = vad.detect_speech_segments(audio.waveform, sample_rate=audio.sample_rate)
        chunks = build_audio_chunks(
            audio.waveform,
            audio.sample_rate,
            speech_segments,
            target_chunk_sec=transcribe_target_sec,
            min_chunk_sec=transcribe_min_sec,
            max_chunk_sec=transcribe_max_sec,
            min_silence_sec=min_silence_sec,
            overlap_pad_sec=0.0,  # 无稿模式无重叠，杜绝重复句子
        )

    warnings: list[AlignmentWarning] = []
    forced_cut_count = sum(1 for c in chunks if c.forced_cut)

    asr = registry.get_asr()
    chunk_texts: list[str] = []
    for idx, c in enumerate(chunks):
        _check_cancel(cancel_event)
        if on_progress:
            pct = 15.0 + 40.0 * (idx / max(1, len(chunks)))
            on_progress(pct, f"语音识别分块 {idx + 1}/{len(chunks)}...")
        txt = asr.transcribe(
            waveform=c.waveform,
            sample_rate=audio.sample_rate,
            language=language,
            cancel_event=cancel_event,
        )
        chunk_texts.append(txt.strip())

    if registry.low_vram_mode:
        registry.unload_asr()

    aligner = registry.get_aligner()
    merged_tokens: list[RawAlignedToken] = []
    non_empty_texts: list[str] = []
    for idx, (c, txt) in enumerate(zip(chunks, chunk_texts)):
        _check_cancel(cancel_event)
        if not txt:
            continue
        non_empty_texts.append(txt)
        if on_progress:
            pct = 55.0 + 35.0 * (idx / max(1, len(chunks)))
            on_progress(pct, f"强制对齐识别结果 {idx + 1}/{len(chunks)}...")
        local_tokens = aligner.align(
            waveform=c.waveform,
            sample_rate=audio.sample_rate,
            text=txt,
            language=language,
        )
        offset = c.pad_start_sec
        for tok in local_tokens:
            merged_tokens.append(
                RawAlignedToken(
                    text=tok.text,
                    start_sec=tok.start_sec + offset,
                    end_sec=tok.end_sec + offset,
                )
            )

    full_transcript = "\n".join(non_empty_texts).strip()
    return full_transcript, LongAlignmentOutput(
        raw_tokens=merged_tokens,
        chunk_count=len(chunks),
        forced_cut_count=forced_cut_count,
        asr_mean_similarity=None,
        warnings=warnings,
    )
