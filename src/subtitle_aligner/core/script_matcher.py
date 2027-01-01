from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from subtitle_aligner.core.text_normalizer import NormalizedTextMap, normalize_for_matching
from subtitle_aligner.exceptions import ScriptAudioMismatchError
from subtitle_aligner.schemas import AlignmentWarning


@dataclass
class ScriptChunkMatch:
    chunk_index: int
    token_start: int
    token_end: int
    spoken_text: str
    similarity: float


@dataclass
class MatchReport:
    matches: list[ScriptChunkMatch]
    mean_similarity: float
    warnings: list[AlignmentWarning]


def _unique_ngram_anchors(
    script_norm: str,
    asr_norm: str,
    *,
    n: int = 5,
) -> list[tuple[int, int]]:
    """提取双方均唯一出现的 N-gram 锚点，并通过 LIS 保证严格单调递增。"""
    if len(script_norm) < n or len(asr_norm) < n:
        return []

    script_counts = Counter(script_norm[i : i + n] for i in range(len(script_norm) - n + 1))
    asr_counts = Counter(asr_norm[i : i + n] for i in range(len(asr_norm) - n + 1))

    script_pos: dict[str, int] = {}
    for i in range(len(script_norm) - n + 1):
        gram = script_norm[i : i + n]
        if script_counts[gram] == 1 and asr_counts.get(gram, 0) == 1:
            script_pos[gram] = i

    if not script_pos:
        return []

    raw_pairs: list[tuple[int, int]] = []
    for j in range(len(asr_norm) - n + 1):
        gram = asr_norm[j : j + n]
        si = script_pos.get(gram)
        if si is not None:
            raw_pairs.append((j, si))

    if not raw_pairs:
        return []

    # 对 script_idx 求最长严格递增子序列（O(K log K)）
    import bisect

    tails: list[int] = []
    tail_indices: list[int] = []
    prev_idx = [-1] * len(raw_pairs)

    for idx, (_, si) in enumerate(raw_pairs):
        pos = bisect.bisect_left(tails, si)
        if pos == len(tails):
            tails.append(si)
            tail_indices.append(idx)
        else:
            tails[pos] = si
            tail_indices[pos] = idx
        if pos > 0:
            prev_idx[idx] = tail_indices[pos - 1]

    lis: list[tuple[int, int]] = []
    cur = tail_indices[-1]
    while cur != -1:
        lis.append(raw_pairs[cur])
        cur = prev_idx[cur]
    lis.reverse()
    return lis


def _map_asr_pos_to_script_pos(
    asr_pos: int,
    script_len: int,
    asr_len: int,
    anchors: list[tuple[int, int]],
) -> int:
    """利用单调锚点将粗 ASR 边界字符位置映射为原稿规范化字符位置。"""
    if asr_pos <= 0:
        return 0
    if asr_pos >= asr_len:
        return script_len
    if not anchors:
        return int(round(script_len * (asr_pos / max(1, asr_len))))

    left_a, left_s = 0, 0
    right_a, right_s = asr_len, script_len
    for a, s in anchors:
        if a <= asr_pos:
            left_a, left_s = a, s
        else:
            right_a, right_s = a, s
            break

    if right_a <= left_a:
        return left_s
    ratio = (asr_pos - left_a) / float(right_a - left_a)
    est = left_s + (right_s - left_s) * ratio
    return max(0, min(script_len, int(round(est))))


def _find_chunk_head_cut(
    script_norm: str,
    next_asr_head: str,
    est_pos: int,
    min_pos: int,
    max_pos: int,
    window_before: int = 120,
    window_after: int = 360,
) -> int:
    """仅用 chunk[k] 的开头文字（next_asr_head）在原稿窗口内精确定位切点。

    设计原因：自回归 ASR 处理长切片时偶发尾部截断（max_new_tokens），
    而每块开头的第 1 个字始终与 chunk.start_sec 严格对齐。
    """
    if not next_asr_head:
        return max(min_pos, min(max_pos, est_pos))

    probe = next_asr_head[:60]
    win_start = max(min_pos, est_pos - window_before)
    win_end = min(max_pos, est_pos + window_after)
    window = script_norm[win_start:win_end]
    if not window:
        return max(min_pos, min(max_pos, est_pos))

    # 1. 最快路径：前 10 字或前 8 字精确命中（若有多次出现，取距 est_pos 最近处）
    for prefix_len in (12, 10, 8):
        if len(probe) >= prefix_len:
            sub = probe[:prefix_len]
            hits: list[int] = []
            start_i = 0
            while True:
                found = window.find(sub, start_i)
                if found == -1:
                    break
                hits.append(win_start + found)
                start_i = found + 1
            if hits:
                return min(hits, key=lambda p: abs(p - est_pos))

    # 2. 容错路径：允许开头有少量同音字/数字写法差异，用最长/首个可靠匹配块回推起点
    matcher = SequenceMatcher(None, window, probe, autojunk=False)
    reliable = [b for b in matcher.get_matching_blocks() if b.size >= 4 and b.b <= 25]
    if reliable:
        # 选取靠前且长度足够可靠的块，按 b.b 回推 chunk 真实首字位置
        best = min(reliable, key=lambda b: (b.b > 10, b.b, -b.size))
        return max(min_pos, min(max_pos, win_start + best.a - best.b))

    return max(min_pos, min(max_pos, est_pos))


def match_head_anchors_to_chunks(
    tmap: NormalizedTextMap,
    chunk_head_asr_texts: list[str],
    chunk_durations: list[float],
    *,
    language: str = "Chinese",
    min_global_similarity: float = 0.50,
    low_chunk_similarity_warn: float = 0.70,
) -> MatchReport:
    """用每块开头短片段（如前 20 秒）的 ASR 文本单调定位原稿切点。

    相比对整块 3.5 分钟跑粗识别：
    1. 彻底规避长切片尾部 max_new_tokens 截断造成的切点左偏；
    2. 推理耗时与显存占用大幅下降（9 块仅需扫描 ~160s 音频）。
    """
    n_chunks = len(chunk_head_asr_texts)
    n_tokens = len(tmap.tokens)
    if n_chunks == 0:
        raise ScriptAudioMismatchError("无可用音频块用于原稿锚定。")

    total_dur = max(0.1, sum(chunk_durations))
    token_norm_starts: list[int] = []
    script_norm_parts: list[str] = []
    sc_cursor = 0
    for dt in tmap.tokens:
        part = normalize_for_matching(dt.spoken, language=language)
        token_norm_starts.append(sc_cursor)
        script_norm_parts.append(part)
        sc_cursor += len(part)
    script_norm = "".join(script_norm_parts)
    script_len = len(script_norm)

    head_norms = [normalize_for_matching(txt, language=language) for txt in chunk_head_asr_texts]
    warnings: list[AlignmentWarning] = []
    sims: list[float] = []

    # 校验第 0 块开头是否与原稿匹配（Fail-Fast）
    if head_norms[0]:
        win0 = script_norm[: min(script_len, max(len(head_norms[0]) * 2, 160))]
        sim0 = _best_head_similarity(win0, head_norms[0][:60])
        sims.append(sim0)
        if sim0 < low_chunk_similarity_warn:
            warnings.append(
                AlignmentWarning(
                    chunk_index=0,
                    start_sec=0.0,
                    end_sec=round(chunk_durations[0], 3),
                    code="LOW_CHUNK_SIMILARITY",
                    message=f"分块 0 开头识别与原稿相似度偏低（{sim0:.2f}）。",
                )
            )
    else:
        sims.append(0.0)

    script_cuts = [0]
    elapsed_dur = chunk_durations[0]
    for k in range(1, n_chunks):
        expected_pos = int(round(script_len * (elapsed_dur / total_dur)))
        head_norm = head_norms[k]
        # 搜索窗口随剩余篇幅动态放宽，保证语速快慢波动也能精准命中
        radius = max(350, int(script_len * 0.14))
        cut = _find_chunk_head_cut(
            script_norm=script_norm,
            next_asr_head=head_norm,
            est_pos=expected_pos,
            min_pos=script_cuts[-1],
            max_pos=script_len,
            window_before=radius,
            window_after=radius,
        )
        script_cuts.append(max(script_cuts[-1], min(script_len, cut)))

        probe = head_norm[:60]
        local_slice = script_norm[cut : min(script_len, cut + max(len(probe) + 20, 80))]
        sim_k = _best_head_similarity(local_slice, probe) if probe else 0.0
        sims.append(sim_k)
        if sim_k < low_chunk_similarity_warn:
            warnings.append(
                AlignmentWarning(
                    chunk_index=k,
                    start_sec=round(elapsed_dur, 3),
                    end_sec=round(elapsed_dur + chunk_durations[k], 3),
                    code="LOW_CHUNK_SIMILARITY",
                    message=f"分块 {k} 开头识别与原稿相似度偏低（{sim_k:.2f}），可能存在删改或切点偏移。",
                )
            )
        elapsed_dur += chunk_durations[k]
    script_cuts.append(script_len)

    mean_sim = sum(sims) / len(sims)
    if mean_sim < min_global_similarity:
        raise ScriptAudioMismatchError(
            f"音频与原稿严重不匹配（分块开头平均相似度={mean_sim:.2f} < 阈值 {min_global_similarity:.2f}）。",
            details={"mean_similarity": round(mean_sim, 4), "chunk_similarities": [round(s, 4) for s in sims]},
        )

    # 映射规范化字符切点到最近的 DisplayToken 边界
    token_cuts = [0]
    for k in range(1, n_chunks):
        target_sc = script_cuts[k]
        best_tok = token_cuts[-1]
        best_dist = abs(token_norm_starts[best_tok] - target_sc) if best_tok < n_tokens else 0
        for ti in range(token_cuts[-1], n_tokens + 1):
            cur_sc = token_norm_starts[ti] if ti < n_tokens else script_len
            d = abs(cur_sc - target_sc)
            if d <= best_dist:
                best_dist = d
                best_tok = ti
            elif cur_sc > target_sc:
                break
        token_cuts.append(best_tok)
    token_cuts.append(n_tokens)

    matches: list[ScriptChunkMatch] = []
    time_cursor = 0.0
    for k in range(n_chunks):
        ts, te = token_cuts[k], token_cuts[k + 1]
        sub_len = sum(len(script_norm_parts[i]) for i in range(ts, te))
        dur = max(0.1, chunk_durations[k])
        cps = sub_len / dur
        if cps > 12.0 or (sub_len > 0 and cps < 0.5):
            warnings.append(
                AlignmentWarning(
                    chunk_index=k,
                    start_sec=round(time_cursor, 3),
                    end_sec=round(time_cursor + dur, 3),
                    code="ABNORMAL_CHUNK_CPS",
                    message=f"分块 {k} 平均语速异常（{cps:.2f} 字/秒），请核查原稿与音频是否匹配。",
                )
            )
        sub_spoken = tmap.spoken_text[tmap.tokens[ts].spoken_start : tmap.tokens[te - 1].spoken_end] if ts < te else ""
        matches.append(
            ScriptChunkMatch(chunk_index=k, token_start=ts, token_end=te, spoken_text=sub_spoken, similarity=sims[k])
        )
        time_cursor += chunk_durations[k]

    return MatchReport(matches=matches, mean_similarity=mean_sim, warnings=warnings)


def _best_head_similarity(script_slice: str, head_probe: str) -> float:
    if not script_slice or not head_probe:
        return 0.0
    cmp_len = min(len(script_slice), max(len(head_probe) + 6, int(len(head_probe) * 1.15)))
    return SequenceMatcher(None, script_slice[:cmp_len], head_probe, autojunk=False).ratio()


def _refine_cut_at_seam(
    script_norm: str,
    prev_asr_tail: str,
    next_asr_head: str,
    est_pos: int,
    min_pos: int,
    max_pos: int,
    window_radius: int = 160,
) -> int:
    """在粗锚点 est_pos 附近用局部精确序列匹配钉死 chunk[k] 开头的文字切点（仅信任 next_asr_head）。"""
    return _find_chunk_head_cut(
        script_norm=script_norm,
        next_asr_head=next_asr_head,
        est_pos=est_pos,
        min_pos=min_pos,
        max_pos=max_pos,
        window_before=window_radius,
        window_after=window_radius,
    )


def match_script_to_chunks(
    tmap: NormalizedTextMap,
    chunk_asr_texts: list[str],
    chunk_durations: list[float],
    *,
    language: str = "Chinese",
    min_global_similarity: float = 0.50,
    low_chunk_similarity_warn: float = 0.70,
) -> MatchReport:
    """将整篇原稿按单调序列锚定切分到各个音频块中。

    关键设计：
    1. 原稿与粗 ASR 文本使用完全相同的 normalize_for_matching 口径（含 TN 与繁简归一）；
    2. 稀疏唯一 N-gram 锚点 + LIS 防止排比句跨块错配；
    3. 计算每块相似度与异常 CPS，低于红线立即 Fail-Fast 抛出 ScriptAudioMismatchError。
    """
    n_chunks = len(chunk_asr_texts)
    n_tokens = len(tmap.tokens)
    if n_chunks == 0:
        raise ScriptAudioMismatchError("无可用音频块用于原稿锚定。")

    if n_chunks == 1:
        norm_script = normalize_for_matching(tmap.cleaned_text, language=language)
        norm_asr = normalize_for_matching(chunk_asr_texts[0], language=language)
        sim = SequenceMatcher(None, norm_script, norm_asr, autojunk=False).ratio() if (norm_script or norm_asr) else 1.0
        warnings: list[AlignmentWarning] = []
        if sim < min_global_similarity:
            raise ScriptAudioMismatchError(
                f"音频与原稿严重不匹配（相似度={sim:.2f} < 阈值 {min_global_similarity:.2f}）。",
                details={"chunk_similarities": [round(sim, 4)]},
            )
        if sim < low_chunk_similarity_warn:
            warnings.append(
                AlignmentWarning(
                    chunk_index=0,
                    start_sec=0.0,
                    end_sec=round(chunk_durations[0], 3),
                    code="LOW_CHUNK_SIMILARITY",
                    message=f"粗识别与原稿相似度偏低（{sim:.2f}），可能存在口播删改或漏读。",
                )
            )
        return MatchReport(
            matches=[
                ScriptChunkMatch(
                    chunk_index=0,
                    token_start=0,
                    token_end=n_tokens,
                    spoken_text=tmap.spoken_text,
                    similarity=sim,
                )
            ],
            mean_similarity=sim,
            warnings=warnings,
        )

    # 1. 构建每个 DisplayToken 对应的规范化字符区间
    token_norm_starts: list[int] = []
    token_norm_ends: list[int] = []
    script_norm_parts: list[str] = []
    sc_cursor = 0
    for dt in tmap.tokens:
        part = normalize_for_matching(dt.spoken, language=language)
        token_norm_starts.append(sc_cursor)
        script_norm_parts.append(part)
        sc_cursor += len(part)
        token_norm_ends.append(sc_cursor)
    script_norm = "".join(script_norm_parts)

    # 2. 双侧同口径归一化每块粗 ASR 文本，拼接带边界索引的长字符流
    asr_norms = [normalize_for_matching(txt, language=language) for txt in chunk_asr_texts]
    asr_boundaries = [0]
    for seg in asr_norms:
        asr_boundaries.append(asr_boundaries[-1] + len(seg))
    asr_full_norm = "".join(asr_norms)

    if not asr_full_norm:
        raise ScriptAudioMismatchError(
            "所有音频块的粗识别文本均为空，无法执行原稿锚定。",
            details={"chunk_count": n_chunks},
        )

    # 3. 稀疏唯一锚点 + LIS（先尝试 5-gram，锚点不足再退回 3-gram）
    anchors = _unique_ngram_anchors(script_norm, asr_full_norm, n=5)
    if len(anchors) < max(3, n_chunks):
        anchors = _unique_ngram_anchors(script_norm, asr_full_norm, n=3)

    # 4. 计算每道边界的规范化字符切点 -> 局部接缝精确对齐 -> 严格单调 token 切点
    script_cuts = [0]
    for k in range(1, n_chunks):
        est_pos = _map_asr_pos_to_script_pos(
            asr_boundaries[k],
            len(script_norm),
            len(asr_full_norm),
            anchors,
        )
        # 优先在 prev_asr 尾部与 next_asr 头部的精确接缝处钉死切点，消除稀疏锚点线性插值漂移
        refined_pos = _refine_cut_at_seam(
            script_norm=script_norm,
            prev_asr_tail=asr_norms[k - 1][-45:],
            next_asr_head=asr_norms[k][:45],
            est_pos=est_pos,
            min_pos=script_cuts[-1],
            max_pos=len(script_norm),
            window_radius=200,
        )
        script_cuts.append(max(script_cuts[-1], min(len(script_norm), refined_pos)))
    script_cuts.append(len(script_norm))

    # 映射规范化字符切点到最近的 DisplayToken 边界
    token_cuts = [0]
    for k in range(1, n_chunks):
        target_sc = script_cuts[k]
        best_tok = token_cuts[-1]
        best_dist = abs(token_norm_starts[best_tok] - target_sc) if best_tok < n_tokens else 0
        for ti in range(token_cuts[-1], n_tokens + 1):
            cur_sc = token_norm_starts[ti] if ti < n_tokens else len(script_norm)
            d = abs(cur_sc - target_sc)
            if d <= best_dist:
                best_dist = d
                best_tok = ti
            elif cur_sc > target_sc:
                break
        token_cuts.append(best_tok)
    token_cuts.append(n_tokens)

    # 5. 逐块计算相似度 & 异常 CPS 预警
    matches: list[ScriptChunkMatch] = []
    warnings = []
    sims: list[float] = []
    time_cursor = 0.0
    for k in range(n_chunks):
        ts = token_cuts[k]
        te = token_cuts[k + 1]
        sub_norm = "".join(script_norm_parts[ts:te])
        asr_seg = asr_norms[k]
        if sub_norm or asr_seg:
            sim = SequenceMatcher(None, sub_norm, asr_seg, autojunk=False).ratio()
        else:
            sim = 1.0
        sims.append(sim)

        dur = max(0.1, chunk_durations[k])
        cps = len(sub_norm) / dur
        if sim < low_chunk_similarity_warn:
            warnings.append(
                AlignmentWarning(
                    chunk_index=k,
                    start_sec=round(time_cursor, 3),
                    end_sec=round(time_cursor + dur, 3),
                    code="LOW_CHUNK_SIMILARITY",
                    message=f"分块 {k} 粗识别与原稿相似度偏低（{sim:.2f}），可能存在即兴删改或漏读。",
                )
            )
        if cps > 12.0 or (len(sub_norm) > 0 and cps < 0.5):
            warnings.append(
                AlignmentWarning(
                    chunk_index=k,
                    start_sec=round(time_cursor, 3),
                    end_sec=round(time_cursor + dur, 3),
                    code="ABNORMAL_CHUNK_CPS",
                    message=f"分块 {k} 平均语速异常（{cps:.2f} 字/秒），请核查原稿与音频是否匹配。",
                )
            )

        if ts < te:
            sp_start = tmap.tokens[ts].spoken_start
            sp_end = tmap.tokens[te - 1].spoken_end
            sub_spoken = tmap.spoken_text[sp_start:sp_end]
        else:
            sub_spoken = ""

        matches.append(
            ScriptChunkMatch(
                chunk_index=k,
                token_start=ts,
                token_end=te,
                spoken_text=sub_spoken,
                similarity=sim,
            )
        )
        time_cursor += chunk_durations[k]

    mean_sim = sum(sims) / len(sims)
    if mean_sim < min_global_similarity:
        raise ScriptAudioMismatchError(
            f"音频与原稿严重不匹配（平均相似度={mean_sim:.2f} < 阈值 {min_global_similarity:.2f}）。",
            details={
                "mean_similarity": round(mean_sim, 4),
                "chunk_similarities": [round(s, 4) for s in sims],
            },
        )

    return MatchReport(matches=matches, mean_similarity=mean_sim, warnings=warnings)
