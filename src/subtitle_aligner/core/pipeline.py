from __future__ import annotations

import threading
import time
from collections.abc import Callable

from subtitle_aligner.settings import Settings, get_settings
from subtitle_aligner.core.audio_preprocessor import preprocess_audio
from subtitle_aligner.core.long_audio_aligner import (
    align_short_or_long_with_script,
    transcribe_and_align_single_pass,
)
from subtitle_aligner.core.span_mapper import map_aligned_tokens_to_words
from subtitle_aligner.core.srt_exporter import (
    apply_cue_padding,
    normalize_and_validate_cues,
    render_srt,
    snap_cue_edges,
)
from subtitle_aligner.core.srt_parser import parse_srt
from subtitle_aligner.core.subtitle_segmenter import (
    build_cues_from_srt_entries,
    segment_words_to_cues,
    visual_char_width,
)
from subtitle_aligner.core.text_normalizer import NormalizedTextMap, build_normalized_text_map
from subtitle_aligner.exceptions import InputValidationError
from subtitle_aligner.models.registry import ModelRegistry
from subtitle_aligner.schemas import AlignmentWarning, AlignRequest, AlignResult, AlignSummary

ProgressCallback = Callable[[float, str], None]


class SubtitlePipeline:
    """顶层唯一总编排器：严格收口三种模式（align / realign_srt / transcribe）。"""

    def __init__(self, settings: Settings | None = None, registry: ModelRegistry | None = None) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or ModelRegistry(self.settings)

    def _build_realign_text_map(
        self,
        srt_text: str,
        language: str,
    ) -> tuple[list, list[tuple[int, int] | None], NormalizedTextMap]:
        entries = parse_srt(srt_text)
        joined_tokens = []
        spoken_parts: list[str] = []
        entry_ranges: list[tuple[int, int] | None] = []
        sp_cursor = 0

        for entry in entries:
            if not entry.spoken_source.strip():
                entry_ranges.append(None)
                continue
            sub_map = build_normalized_text_map(
                entry.spoken_source,
                strip_markdown=False,
                strip_bracketed_notes=False,
                language=language,
            )
            if not sub_map.tokens:
                entry_ranges.append(None)
                continue

            if spoken_parts:
                spoken_parts.append(" ")
                sp_cursor += 1

            tok_start = len(joined_tokens)
            for dt in sub_map.tokens:
                dt.index = len(joined_tokens)
                dt.spoken_start += sp_cursor
                dt.spoken_end += sp_cursor
                joined_tokens.append(dt)
            spoken_parts.append(sub_map.spoken_text)
            sp_cursor += len(sub_map.spoken_text)
            entry_ranges.append((tok_start, len(joined_tokens)))

        combined_map = NormalizedTextMap(
            original_text=srt_text,
            cleaned_text="\n".join(e.spoken_source for e in entries if e.spoken_source),
            spoken_text="".join(spoken_parts),
            tokens=joined_tokens,
        )
        return entries, entry_ranges, combined_map

    def run(
        self,
        request: AlignRequest,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AlignResult:
        t0 = time.perf_counter()

        # 显式输入校验
        if request.mode == "align" and not (request.script_text and request.script_text.strip()):
            raise InputValidationError("align 模式必须提供非空的 script_text。")
        if request.mode == "realign_srt" and not (request.srt_text and request.srt_text.strip()):
            raise InputValidationError("realign_srt 模式必须提供非空的 srt_text。")

        # Stage 1: 零漂移音频预处理
        if on_progress:
            on_progress(5.0, "正在读取并归一化音频...")
        audio = preprocess_audio(request.audio_path, target_sr=self.settings.target_sample_rate)

        warnings = []
        entries = None
        entry_ranges = None

        if request.mode == "align":
            tmap = build_normalized_text_map(
                request.script_text or "",
                strip_markdown=request.strip_markdown,
                strip_bracketed_notes=request.strip_bracketed_notes,
                language=request.language,
            )
            if not tmap.tokens:
                raise InputValidationError("清洗后的原稿为空，无有效可对齐文字。")
            long_out = align_short_or_long_with_script(
                audio=audio,
                tmap=tmap,
                registry=self.registry,
                language=request.language,
                short_direct_limit_sec=self.settings.short_audio_direct_limit_sec,
                chunk_target_sec=self.settings.chunk_target_sec,
                chunk_min_sec=self.settings.chunk_min_sec,
                chunk_max_sec=self.settings.chunk_max_sec,
                min_silence_sec=self.settings.min_silence_ms / 1000.0,
                chunk_overlap_pad_sec=self.settings.chunk_overlap_pad_sec,
                min_global_similarity=self.settings.min_global_similarity,
                low_chunk_similarity_warn=self.settings.low_chunk_similarity_warn,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
        elif request.mode == "realign_srt":
            entries, entry_ranges, tmap = self._build_realign_text_map(
                request.srt_text or "",
                language=request.language,
            )
            if not tmap.tokens:
                raise InputValidationError("旧 SRT 中无有效可对齐口播文字。")
            long_out = align_short_or_long_with_script(
                audio=audio,
                tmap=tmap,
                registry=self.registry,
                language=request.language,
                short_direct_limit_sec=self.settings.short_audio_direct_limit_sec,
                chunk_target_sec=self.settings.chunk_target_sec,
                chunk_min_sec=self.settings.chunk_min_sec,
                chunk_max_sec=self.settings.chunk_max_sec,
                min_silence_sec=self.settings.min_silence_ms / 1000.0,
                chunk_overlap_pad_sec=self.settings.chunk_overlap_pad_sec,
                min_global_similarity=self.settings.min_global_similarity,
                low_chunk_similarity_warn=self.settings.low_chunk_similarity_warn,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
        else:
            # transcribe 模式：单遍切块，避免重复跑 ASR
            transcript, long_out = transcribe_and_align_single_pass(
                audio=audio,
                registry=self.registry,
                language=request.language,
                short_direct_limit_sec=self.settings.short_audio_direct_limit_sec,
                chunk_target_sec=self.settings.chunk_target_sec,
                chunk_min_sec=self.settings.chunk_min_sec,
                chunk_max_sec=self.settings.chunk_max_sec,
                min_silence_sec=self.settings.min_silence_ms / 1000.0,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            tmap = build_normalized_text_map(
                transcript,
                strip_markdown=False,
                strip_bracketed_notes=False,
                language=request.language,
            )

        warnings.extend(long_out.warnings)

        # Stage 4: SpanMapper 回映 + 局部修补
        if on_progress:
            on_progress(92.0, "正在回映字级时间戳...")
        words, map_warnings, zero_repaired_words = map_aligned_tokens_to_words(
            tmap=tmap,
            raw_tokens=long_out.raw_tokens,
            audio_duration_sec=audio.audio_duration_sec,
        )
        warnings.extend(map_warnings)

        # Stage 5: 断句封装 / 旧 SRT 回填
        if request.mode == "realign_srt" and entries is not None and entry_ranges is not None:
            raw_cues = build_cues_from_srt_entries(entries, entry_ranges, words)
        else:
            raw_cues = segment_words_to_cues(
                words,
                max_chars_per_line=request.max_chars_per_line,
                min_chars_per_line=request.min_chars_per_line,
                pause_split_threshold_sec=request.pause_split_threshold_sec,
                strip_trailing_punct=request.strip_trailing_punct,
                strip_all_punct=request.strip_all_punct,
            )

        # Stage 6: 强校验、可选空闲区间放宽与渲染（words.json 保持纯物理时间不变）
        cues, zero_repaired_cues = normalize_and_validate_cues(
            raw_cues,
            audio_duration_sec=audio.audio_duration_sec,
            min_cue_duration_ms=request.min_cue_duration_ms,
        )
        if request.pad_start_ms > 0 or request.pad_end_ms > 0:
            cues = apply_cue_padding(
                cues,
                audio_duration_sec=audio.audio_duration_sec,
                pad_start_ms=request.pad_start_ms,
                pad_end_ms=request.pad_end_ms,
                min_gap_ms=request.min_gap_ms,
            )
        if request.snap_edges:
            cues = snap_cue_edges(cues, audio_duration_sec=audio.audio_duration_sec)
        if request.pad_start_ms > 0 or request.pad_end_ms > 0 or request.snap_edges:
            cues, _ = normalize_and_validate_cues(
                cues,
                audio_duration_sec=audio.audio_duration_sec,
                min_cue_duration_ms=request.min_cue_duration_ms,
            )
        srt_content = render_srt(cues)

        # 自动巡检极端异常语速条目（防止分块接缝错位或局部坍缩静默混过）
        for cue in cues:
            dur_sec = max(0.001, (cue.end_ms - cue.start_ms) / 1000.0)
            n_chars = len(cue.text.replace(" ", ""))
            cue_cps = n_chars / dur_sec
            if (n_chars >= 4 and cue_cps > 12.0) or (n_chars >= 3 and cue_cps < 0.8):
                warnings.append(
                    AlignmentWarning(
                        chunk_index=-1,
                        start_sec=round(cue.start_ms / 1000.0, 3),
                        end_sec=round(cue.end_ms / 1000.0, 3),
                        code="ABNORMAL_LOCAL_ALIGNMENT",
                        message=f"字幕 #{cue.index} 局部语速异常（{cue_cps:.1f} 字/秒，{n_chars} 字 / {dur_sec:.2f}s）：{cue.text}",
                    )
                )

        elapsed = time.perf_counter() - t0
        interpolated_count = sum(1 for w in words if w.interpolated)
        coverage = 1.0 - (interpolated_count / len(words)) if words else 0.0
        char_count = tmap.char_count
        speech_span = max(0.001, (cues[-1].end_ms - cues[0].start_ms) / 1000.0)
        avg_cps = char_count / speech_span
        max_line_chars = max(
            (int(round(visual_char_width(line))) for c in cues for line in c.text.split("\n")),
            default=0,
        )

        summary = AlignSummary(
            mode=request.mode,
            language=request.language,
            audio_duration_sec=round(audio.audio_duration_sec, 3),
            cue_count=len(cues),
            char_count=char_count,
            normalized_char_count=tmap.spoken_char_count,
            chunk_count=long_out.chunk_count,
            first_cue_start_sec=round(cues[0].start_ms / 1000.0, 3),
            last_cue_end_sec=round(cues[-1].end_ms / 1000.0, 3),
            avg_cps=round(avg_cps, 2),
            max_line_chars=max_line_chars,
            alignment_coverage=round(coverage, 4),
            zero_duration_repaired_count=zero_repaired_words + zero_repaired_cues,
            forced_cut_count=long_out.forced_cut_count,
            asr_mean_similarity=round(long_out.asr_mean_similarity, 4) if long_out.asr_mean_similarity is not None else None,
            model_versions=self.registry.loaded_model_names(),
            elapsed_sec=round(elapsed, 3),
            alignment_warnings=warnings,
        )
        if on_progress:
            on_progress(100.0, "完成")

        return AlignResult(
            cues=cues,
            words=words,
            srt_content=srt_content,
            summary=summary,
        )
