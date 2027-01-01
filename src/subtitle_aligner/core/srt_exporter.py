from __future__ import annotations

import json
from pathlib import Path

from subtitle_aligner.exceptions import TimelineValidationError
from subtitle_aligner.schemas import AlignResult, SubtitleCue


def format_ms_to_srt_time(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def normalize_and_validate_cues(
    cues: list[SubtitleCue],
    audio_duration_sec: float,
    *,
    min_cue_duration_ms: int = 80,
) -> tuple[list[SubtitleCue], int]:
    """执行时间轴合法性修补与 4 条确定性断言。

    1. cue_count > 0
    2. 0 <= start_ms < end_ms <= audio_duration_ms + 100
    3. 相邻条严格单调不重叠：cue[i].end_ms <= cue[i+1].start_ms
    4. 重新连续编排 1-based index
    """
    if not cues:
        raise TimelineValidationError("输出字幕条目为空（cue_count == 0）。")

    max_ms = int(round(audio_duration_sec * 1000.0)) + 100
    fixed: list[SubtitleCue] = []
    repaired_count = 0

    for idx, cue in enumerate(cues):
        s = max(0, min(int(cue.start_ms), max_ms - 1))
        e = max(s, min(int(cue.end_ms), max_ms))

        # 避免与上一条产生微重叠（以中点或上一条末尾收齐）
        if fixed and s < fixed[-1].end_ms:
            if fixed[-1].end_ms - s <= 40:
                mid = (fixed[-1].end_ms + s) // 2
                prev_end = max(fixed[-1].start_ms + 1, mid)
                fixed[-1] = fixed[-1].model_copy(update={"end_ms": prev_end})
                s = prev_end
            else:
                s = fixed[-1].end_ms

        if e <= s:
            next_start = cues[idx + 1].start_ms if idx + 1 < len(cues) else max_ms
            target_e = min(max_ms, max(s + 1, min(next_start, s + min_cue_duration_ms)))
            if target_e <= s:
                s = max(fixed[-1].end_ms if fixed else 0, max_ms - min_cue_duration_ms)
                target_e = max(s + 1, max_ms)
            e = target_e
            repaired_count += 1

        fixed.append(
            SubtitleCue(
                index=idx + 1,
                start_ms=s,
                end_ms=e,
                text=cue.text,
            )
        )

    # 强断言
    for i, cue in enumerate(fixed):
        if not (0 <= cue.start_ms < cue.end_ms <= max_ms):
            raise TimelineValidationError(
                f"字幕条 #{cue.index} 时间轴非法: [{cue.start_ms}, {cue.end_ms}] ms, 音频上限={max_ms} ms。"
            )
        if i > 0 and fixed[i - 1].end_ms > cue.start_ms:
            raise TimelineValidationError(
                f"字幕条 #{fixed[i - 1].index} 与 #{cue.index} 重叠: "
                f"{fixed[i - 1].end_ms}ms > {cue.start_ms}ms。"
            )

    return fixed, repaired_count


def apply_cue_padding(
    cues: list[SubtitleCue],
    audio_duration_sec: float,
    *,
    pad_start_ms: int = 0,
    pad_end_ms: int = 0,
    min_gap_ms: int = 0,
) -> list[SubtitleCue]:
    """仅在相邻空闲区间内安全放宽每条字幕首尾时间，绝不侵占相邻台词或造成重叠。

    原则：
    - 若空隙足够（gap - min_gap_ms >= pad_end_ms + pad_start_ms），前后各吃满目标缓冲；
    - 若空隙紧张，仅按比例瓜分可用余量（avail = max(0, gap - min_gap_ms)）；
    - 首条不低于 0ms，末条不超过音频总时长。
    """
    pad_s = max(0, int(pad_start_ms))
    pad_e = max(0, int(pad_end_ms))
    min_gap = max(0, int(min_gap_ms))
    if not cues or (pad_s == 0 and pad_e == 0):
        return cues

    audio_max_ms = int(round(audio_duration_sec * 1000.0))
    starts = [c.start_ms for c in cues]
    ends = [c.end_ms for c in cues]
    n = len(cues)

    # 首条向左、末条向右
    starts[0] = max(0, starts[0] - pad_s)
    ends[-1] = min(audio_max_ms, ends[-1] + pad_e)

    # 相邻条之间的空闲区间按需/按比例分配
    total_want = pad_e + pad_s
    for i in range(n - 1):
        gap = starts[i + 1] - ends[i]
        avail = max(0, gap - min_gap)
        if avail <= 0:
            continue
        if avail >= total_want:
            ends[i] += pad_e
            starts[i + 1] -= pad_s
        else:
            share_e = int(round(avail * (pad_e / total_want)))
            share_s = avail - share_e
            ends[i] += share_e
            starts[i + 1] -= share_s

    return [
        SubtitleCue(index=c.index, start_ms=starts[i], end_ms=ends[i], text=c.text)
        for i, c in enumerate(cues)
    ]


def snap_cue_edges(
    cues: list[SubtitleCue],
    audio_duration_sec: float,
) -> list[SubtitleCue]:
    """将首条字幕起点顶到 0ms、末条字幕终点顶到音频物理总时长（专供字幕驱动视频时间轴）。"""
    if not cues:
        return cues
    audio_max_ms = max(1, int(round(audio_duration_sec * 1000.0)))
    out = list(cues)
    first = out[0]
    out[0] = first.model_copy(update={"start_ms": 0, "end_ms": max(1, first.end_ms)})
    last = out[-1]
    out[-1] = last.model_copy(update={"end_ms": max(last.start_ms + 1, audio_max_ms)})
    return out


def render_srt(cues: list[SubtitleCue]) -> str:
    blocks: list[str] = []
    for cue in cues:
        start_str = format_ms_to_srt_time(cue.start_ms)
        end_str = format_ms_to_srt_time(cue.end_ms)
        blocks.append(f"{cue.index}\n{start_str} --> {end_str}\n{cue.text}")
    return "\n\n".join(blocks) + "\n"


def export_artifacts(result: AlignResult, out_dir: str | Path) -> tuple[Path, Path, Path]:
    """导出标准三件套产物：output.srt、words.json、summary.json。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    srt_path = target_dir / "output.srt"
    words_path = target_dir / "words.json"
    summary_path = target_dir / "summary.json"

    srt_path.write_text(result.srt_content, encoding="utf-8")
    words_path.write_text(
        json.dumps([w.model_dump() for w in result.words], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(result.summary.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return srt_path, words_path, summary_path
