from __future__ import annotations

from subtitle_aligner.core.srt_parser import SrtEntry
from subtitle_aligner.schemas import SubtitleCue, WordTimestamp

_STRONG_PUNCT = set("。？！；.!?;")
_MEDIUM_PUNCT = set("，、：,:")
_STRIP_TAIL_PUNCT = set("，、。；,;.")
_MID_PAUSE_PUNCT = set("，、；：。？！,;:?!.")


def visual_char_width(text: str) -> float:
    """估算字幕显示宽度（汉字=1.0，ASCII/英文/数字=0.55）。"""
    width = 0.0
    for ch in text:
        if ord(ch) < 128:
            width += 0.55
        else:
            width += 1.0
    return width


def _group_width(words: list[WordTimestamp]) -> float:
    return sum(visual_char_width(w.text + w.trailing_punct) for w in words)


def _join_words_text(
    words: list[WordTimestamp],
    strip_trailing_punct: bool,
    strip_all_punct: bool = True,
) -> str:
    parts: list[str] = []
    for idx, w in enumerate(words):
        if idx > 0:
            prev = words[idx - 1]
            # 保留英文/数字连字符（如 Orch-OR）
            if (
                prev.trailing_punct == "-"
                and prev.text
                and w.text
                and prev.text[-1].isascii()
                and prev.text[-1].isalnum()
                and w.text[0].isascii()
                and w.text[0].isalnum()
            ):
                parts.append("-")
            elif strip_all_punct and prev.trailing_punct and _has_any_punct(prev.trailing_punct, _MID_PAUSE_PUNCT):
                # 句中停顿标点转为空格，保证阅读流畅（如 火候 油温）
                if parts and parts[-1] != " ":
                    parts.append(" ")
            elif (
                prev.text
                and w.text
                and prev.text[-1].isascii()
                and prev.text[-1].isalnum()
                and w.text[0].isascii()
                and w.text[0].isalnum()
                and not prev.trailing_punct
            ):
                parts.append(" ")

        parts.append(w.text)
        if not strip_all_punct and w.trailing_punct:
            parts.append(w.trailing_punct)

    line = "".join(parts).strip()
    if not strip_all_punct and strip_trailing_punct and line:
        # 仅剥离末尾单标点，不误伤小数点（如 3.14）或省略号（...）
        if not line.endswith("...") and not line.endswith("…"):
            while line and line[-1] in _STRIP_TAIL_PUNCT:
                line = line[:-1]
    return line.strip()


def _has_any_punct(punct: str, charset: set[str]) -> bool:
    return any(ch in charset for ch in punct)


def _chinese_word_boundaries(words: list[WordTimestamp]) -> set[int]:
    """基于 jieba 分词计算合法词边界索引（返回的 index 表示允许在 words[index-1] 与 words[index] 之间断行）。"""
    # 若分词库不可用，退化为所有位置均允许（由标点/停顿/平衡评分兜底）
    all_positions = set(range(1, len(words)))
    try:
        import jieba
    except ImportError:
        return all_positions

    # 建立每个 DisplayToken 在拼接文本中的起始/结束字符偏移
    text_parts: list[str] = []
    char_to_end_tok: dict[int, int] = {}
    cursor = 0
    for idx, w in enumerate(words):
        seg = w.text
        text_parts.append(seg)
        cursor += len(seg)
        char_to_end_tok[cursor] = idx + 1

    joined = "".join(text_parts)
    if not joined:
        return all_positions

    boundaries: set[int] = set()
    pos = 0
    for tok in jieba.cut(joined, cut_all=False):
        pos += len(tok)
        if pos in char_to_end_tok:
            b = char_to_end_tok[pos]
            if 1 <= b < len(words):
                boundaries.add(b)
    return boundaries if boundaries else all_positions


def _natural_break_bonus(words: list[WordTimestamp], split_idx: int) -> float:
    """常见中文语义弱边界加分（如动词动态助词后、连词/副词/介词前；避免指示词/介词悬在行尾）。"""
    left = words[split_idx - 1].text
    left2 = (words[split_idx - 2].text + left) if split_idx >= 2 else left
    right = words[split_idx].text
    right2 = (words[split_idx].text + words[split_idx + 1].text) if split_idx + 1 < len(words) else right
    bonus = 0.0
    if left in {"的", "着", "了", "过"}:
        bonus += 1.5
    if left in {"是", "在", "都", "也", "就", "把", "被", "给", "对", "从", "向", "和", "与", "或", "这", "那"}:
        # 避免把虚词/指示词孤零零挂在行尾
        bonus -= 2.5
    if left2 in {"这件", "那件", "这个", "那个", "这种", "那种", "这些", "那些", "一个", "一种", "一块", "一条", "一位"}:
        bonus -= 3.5
    if right2 in {"而且", "但是", "并且", "因为", "所以", "或者", "而是", "就是", "可以", "能够", "如果", "虽然", "然后", "接着", "都在", "正在", "居然", "其实", "甚至", "同时", "最后", "不过"}:
        bonus += 2.5
    elif right in {"但", "而", "却", "让", "把", "被", "在", "用", "向", "对", "从"}:
        bonus += 1.0
    return bonus


def _split_long_clause_balanced(
    words: list[WordTimestamp],
    max_width: float,
    pause_threshold_sec: float,
) -> list[list[WordTimestamp]]:
    """无标点超长句优先在「词边界 + 标点/停顿 + 语义弱边界」处均衡切分，绝不拦腰拆词。"""
    total_w = _group_width(words)
    if total_w <= max_width or len(words) <= 1:
        return [words]

    word_boundaries = _chinese_word_boundaries(words)

    best_idx = -1
    best_score = -1e9
    running = 0.0
    for i in range(len(words) - 1):
        running += visual_char_width(words[i].text + words[i].trailing_punct)
        rem = total_w - running
        if running < 2.0 or rem < 2.0:
            continue
        split_idx = i + 1
        gap = words[split_idx].start_sec - words[i].end_sec

        # 强保护：绝不在中文词内部拆开（除非没有任何合法词边界）
        is_word_boundary = split_idx in word_boundaries
        wb_score = 15.0 if is_word_boundary else -100.0

        # 若紧跟标点，额外高优先级
        punct_bonus = 12.0 if _has_any_punct(words[i].trailing_punct, _MEDIUM_PUNCT) else 0.0
        # 真实声学停顿加分（细粒度区分明显停顿与轻微气口）
        if gap >= pause_threshold_sec:
            pause_bonus = 6.0
        elif gap >= 0.16:
            pause_bonus = 2.5
        else:
            pause_bonus = 0.0
        fit_bonus = 6.0 if (running <= max_width and rem <= max_width) else 0.0
        balance = -abs(running - total_w * 0.5) * 0.55
        phrase_bonus = _natural_break_bonus(words, split_idx) if is_word_boundary else 0.0

        score = wb_score + punct_bonus + pause_bonus + fit_bonus + balance + phrase_bonus
        if score > best_score:
            best_score = score
            best_idx = split_idx

    if best_idx <= 0 or best_idx >= len(words):
        best_idx = max(1, len(words) // 2)

    return (
        _split_long_clause_balanced(words[:best_idx], max_width, pause_threshold_sec)
        + _split_long_clause_balanced(words[best_idx:], max_width, pause_threshold_sec)
    )


def segment_words_to_cues(
    words: list[WordTimestamp],
    *,
    max_chars_per_line: float = 20.0,
    min_chars_per_line: float = 4.0,
    pause_split_threshold_sec: float = 0.35,
    strip_trailing_punct: bool = True,
    strip_all_punct: bool = True,
) -> list[SubtitleCue]:
    """两阶段确定性智能断句器：
    1) 先按强/中标点与声学停顿切出自然语义短句（不在词中硬折行）；
    2) 仅对超过视觉宽度上限的短句做标点/停顿优先的均衡切分；
    3) 合并可安全并入的极短尾句。
    """
    if not words:
        return []

    # 阶段 1：先按强句末标点切分成完整句子
    sentences: list[list[WordTimestamp]] = []
    cur_sent: list[WordTimestamp] = []
    for w in words:
        cur_sent.append(w)
        if _has_any_punct(w.trailing_punct, _STRONG_PUNCT):
            sentences.append(cur_sent)
            cur_sent = []
    if cur_sent:
        sentences.append(cur_sent)

    # 阶段 2：句子内按句中标点 / 停顿拆成自然短句
    clauses: list[list[WordTimestamp]] = []
    for sent in sentences:
        sent_w = _group_width(sent)
        if sent_w <= max_chars_per_line:
            clauses.append(sent)
            continue

        cur: list[WordTimestamp] = []
        for idx, w in enumerate(sent):
            cur.append(w)
            is_last = idx == len(sent) - 1
            if is_last:
                break
            next_w = sent[idx + 1]
            gap = next_w.start_sec - w.end_sec
            cur_w = _group_width(cur)

            if _has_any_punct(w.trailing_punct, _MEDIUM_PUNCT) and cur_w >= min(min_chars_per_line, max_chars_per_line * 0.5):
                clauses.append(cur)
                cur = []
                continue
            if gap >= pause_split_threshold_sec and cur_w >= min_chars_per_line:
                clauses.append(cur)
                cur = []
                continue
        if cur:
            clauses.append(cur)

    # 阶段 3：合并相邻不超宽且非强结尾的短句（减少过碎字幕），避免出现“第一种”单独短句过于破碎
    coalesced: list[list[WordTimestamp]] = []
    for grp in clauses:
        if coalesced:
            prev = coalesced[-1]
            prev_ends_strong = _has_any_punct(prev[-1].trailing_punct, _STRONG_PUNCT)
            prev_w = _group_width(prev)
            grp_w = _group_width(grp)
            gap = grp[0].start_sec - prev[-1].end_sec
            if (
                not prev_ends_strong
                and prev_w + grp_w <= max_chars_per_line
                and gap < 0.8
                and (prev_w < min_chars_per_line or grp_w < min_chars_per_line)
            ):
                coalesced[-1] = prev + grp
                continue
        coalesced.append(grp)

    # 阶段 4：仅对仍超宽的短句执行标点/停顿优先的均衡切分
    final_groups: list[list[WordTimestamp]] = []
    for grp in coalesced:
        if _group_width(grp) > max_chars_per_line and len(grp) > 1:
            final_groups.extend(_split_long_clause_balanced(grp, max_chars_per_line, pause_split_threshold_sec))
        else:
            final_groups.append(grp)

    cues: list[SubtitleCue] = []
    for grp in final_groups:
        text = _join_words_text(
            grp,
            strip_trailing_punct=strip_trailing_punct,
            strip_all_punct=strip_all_punct,
        )
        if not text:
            continue
        start_ms = int(round(grp[0].start_sec * 1000.0))
        end_ms = int(round(grp[-1].end_sec * 1000.0))
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
            )
        )
    return cues


def build_cues_from_srt_entries(
    entries: list[SrtEntry],
    entry_token_ranges: list[tuple[int, int] | None],
    words: list[WordTimestamp],
) -> list[SubtitleCue]:
    """realign_srt 专用：100% 保留原 SRT 条目数、文字与内部换行，仅回填新时间戳。"""
    cues: list[SubtitleCue] = []
    for idx, entry in enumerate(entries):
        rng = entry_token_ranges[idx]
        if rng is not None and rng[1] > rng[0]:
            ts, te = rng
            start_ms = int(round(words[ts].start_sec * 1000.0))
            end_ms = int(round(words[te - 1].end_sec * 1000.0))
        else:
            start_ms = entry.orig_start_ms
            end_ms = entry.orig_end_ms

        cues.append(
            SubtitleCue(
                index=idx + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                text=entry.raw_text,
            )
        )
    return cues
