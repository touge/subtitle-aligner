from __future__ import annotations

import re
from difflib import SequenceMatcher

from subtitle_aligner.core.text_normalizer import NormalizedTextMap
from subtitle_aligner.schemas import AlignmentWarning, RawAlignedToken, WordTimestamp

_STRIP_FOR_MATCH_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")


def _canon(text: str) -> str:
    return _STRIP_FOR_MATCH_RE.sub("", text.lower())


def map_aligned_tokens_to_words(
    tmap: NormalizedTextMap,
    raw_tokens: list[RawAlignedToken],
    audio_duration_sec: float,
    *,
    min_token_duration_sec: float = 0.02,
    chunk_index: int = 0,
) -> tuple[list[WordTimestamp], list[AlignmentWarning], int]:
    """将模型输出的 RawAlignedToken 按文本顺序回映至原稿展示 Token。

    关键设计：
    1. 绝不假定 len(raw_tokens) == len(spoken_chars)，改用字符流顺序匹配；
    2. 对孤立未命中字与 80ms bin 零时长字做局部缝隙单调插值修补，绝不破坏相邻句。
    """
    warnings: list[AlignmentWarning] = []
    n_tokens = len(tmap.tokens)
    if n_tokens == 0:
        return [], warnings, 0

    # 1. 构建 spoken 字符 -> (start_sec, end_sec) 的映射表
    spoken_chars: list[str] = []
    spoken_to_norm_pos: list[int] = []
    for pos, ch in enumerate(tmap.spoken_text):
        c = _canon(ch)
        if c:
            spoken_chars.append(c)
            spoken_to_norm_pos.append(pos)
    spoken_norm = "".join(spoken_chars)

    aligned_chars: list[str] = []
    aligned_times: list[tuple[float, float]] = []
    for tok in raw_tokens:
        c = _canon(tok.text)
        if not c:
            continue
        start = max(0.0, min(float(tok.start_sec), audio_duration_sec))
        end = max(start, min(float(tok.end_sec), audio_duration_sec))
        dur = end - start
        k = len(c)
        for i, ch in enumerate(c):
            cs = start + dur * (i / k)
            ce = start + dur * ((i + 1) / k)
            aligned_chars.append(ch)
            aligned_times.append((cs, ce))
    aligned_norm = "".join(aligned_chars)

    # 使用 SequenceMatcher 将 aligned_norm 字符时间戳回映到 spoken_norm 字符位置
    char_start: list[float | None] = [None] * len(tmap.spoken_text)
    char_end: list[float | None] = [None] * len(tmap.spoken_text)

    if spoken_norm and aligned_norm:
        matcher = SequenceMatcher(None, spoken_norm, aligned_norm, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    norm_pos = spoken_to_norm_pos[i1 + offset]
                    char_start[norm_pos], char_end[norm_pos] = aligned_times[j1 + offset]
            elif tag == "replace" and (i2 - i1) == (j2 - j1):
                # 同长替换（常见繁简/同音小差异）直接一一回填
                for offset in range(i2 - i1):
                    norm_pos = spoken_to_norm_pos[i1 + offset]
                    char_start[norm_pos], char_end[norm_pos] = aligned_times[j1 + offset]

    # 2. 按 DisplayToken 的 [spoken_start, spoken_end) 汇总时间戳
    raw_spans: list[tuple[float | None, float | None]] = []
    for dt in tmap.tokens:
        s_vals = [char_start[p] for p in range(dt.spoken_start, dt.spoken_end) if char_start[p] is not None]
        e_vals = [char_end[p] for p in range(dt.spoken_start, dt.spoken_end) if char_end[p] is not None]
        if s_vals and e_vals:
            raw_spans.append((min(s_vals), max(e_vals)))
        else:
            raw_spans.append((None, None))

    # 3. 局部缝隙线性插值修补未命中 Token
    interpolated_flags = [False] * n_tokens
    resolved_starts = [s for s, _ in raw_spans]
    resolved_ends = [e for _, e in raw_spans]

    i = 0
    while i < n_tokens:
        if resolved_starts[i] is not None and resolved_ends[i] is not None:
            i += 1
            continue
        gap_start_idx = i
        while i < n_tokens and (resolved_starts[i] is None or resolved_ends[i] is None):
            i += 1
        gap_end_idx = i  # exclusive

        left_time = resolved_ends[gap_start_idx - 1] if gap_start_idx > 0 else 0.0
        right_time = resolved_starts[gap_end_idx] if gap_end_idx < n_tokens else audio_duration_sec
        if left_time is None:
            left_time = 0.0
        if right_time is None or right_time < left_time:
            right_time = min(audio_duration_sec, left_time + min_token_duration_sec * (gap_end_idx - gap_start_idx))

        count = gap_end_idx - gap_start_idx
        span_dur = max(0.0, right_time - left_time)
        for k in range(count):
            idx = gap_start_idx + k
            resolved_starts[idx] = left_time + span_dur * (k / count)
            resolved_ends[idx] = left_time + span_dur * ((k + 1) / count)
            interpolated_flags[idx] = True

        warnings.append(
            AlignmentWarning(
                chunk_index=chunk_index,
                start_sec=round(float(left_time), 3),
                end_sec=round(float(right_time), 3),
                code="INTERPOLATED_TOKEN",
                message=f"对 {count} 个未直接命中的 Token 执行了局部缝隙插值修补。",
            )
        )

    # 4. 单调性校验 + 零时长修补（避免 Stage 6 start_ms < end_ms 断言碰撞）
    zero_repaired = 0
    words: list[WordTimestamp] = []
    prev_end = 0.0
    for idx, dt in enumerate(tmap.tokens):
        s = max(prev_end, float(resolved_starts[idx] or 0.0))
        e = max(s, float(resolved_ends[idx] or s))
        repaired = False
        if e - s < 0.001:
            next_s = float(resolved_starts[idx + 1]) if idx + 1 < n_tokens and resolved_starts[idx + 1] is not None else audio_duration_sec
            target_e = min(audio_duration_sec, max(s + min_token_duration_sec, min(next_s, s + 0.08)))
            if target_e > s:
                e = target_e
            else:
                # 贴近音频尾，略向前借位
                s = max(0.0, audio_duration_sec - min_token_duration_sec)
                e = audio_duration_sec
            repaired = True
            zero_repaired += 1

        prev_end = e
        words.append(
            WordTimestamp(
                index=idx,
                text=dt.text,
                spoken=dt.spoken,
                start_sec=round(s, 4),
                end_sec=round(e, 4),
                trailing_punct=dt.trailing_punct,
                interpolated=interpolated_flags[idx],
                repaired_duration=repaired,
            )
        )

    return words, warnings, zero_repaired
