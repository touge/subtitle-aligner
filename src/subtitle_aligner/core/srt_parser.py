from __future__ import annotations

import re
from dataclasses import dataclass

from subtitle_aligner.exceptions import SrtParseError

_TIME_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_SFX_ONLY_RE = re.compile(r"^[\[\(（【][^\]\)）】]*[\]\)）】]$")


def _hms_ms_to_ms(h: str, m: str, s: str, ms: str) -> int:
    return ((int(h) * 3600) + (int(m) * 60) + int(s)) * 1000 + int(ms)


@dataclass
class SrtEntry:
    """旧 SRT 解析条目（100% 保留原始文字与换行）。"""

    index: int
    orig_start_ms: int
    orig_end_ms: int
    raw_text: str        # 原始文字（含 \n 与样式标签）
    spoken_source: str   # 剥离样式标签后的纯对齐文字（SFX 条目为空串）


def strip_style_tags(text: str) -> str:
    cleaned = _ASS_TAG_RE.sub("", text)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def parse_srt(srt_text: str) -> list[SrtEntry]:
    """严谨解析 SRT 文本，保留每条原始文字与内部换行。"""
    normalized = srt_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise SrtParseError("旧 SRT 内容为空。")

    blocks = re.split(r"\n{2,}", normalized)
    entries: list[SrtEntry] = []

    for block in blocks:
        lines = [ln for ln in block.split("\n")]
        if len(lines) < 2:
            continue

        time_line_idx = 0
        if lines[0].strip().isdigit():
            time_line_idx = 1
        if time_line_idx >= len(lines):
            continue

        match = _TIME_RE.match(lines[time_line_idx])
        if not match:
            raise SrtParseError(f"无法解析 SRT 时间轴行: {lines[time_line_idx]!r}")

        start_ms = _hms_ms_to_ms(*match.groups()[:4])
        end_ms = _hms_ms_to_ms(*match.groups()[4:])
        raw_text = "\n".join(lines[time_line_idx + 1 :]).strip()
        stripped = strip_style_tags(raw_text)
        # 纯音效/环境注记（如 [音乐] / （笑声））不参与强制对齐
        if _SFX_ONLY_RE.match(stripped.replace("\n", "").strip()):
            spoken_source = ""
        else:
            spoken_source = stripped

        entries.append(
            SrtEntry(
                index=len(entries) + 1,
                orig_start_ms=start_ms,
                orig_end_ms=end_ms,
                raw_text=raw_text,
                spoken_source=spoken_source,
            )
        )

    if not entries:
        raise SrtParseError("未从 SRT 中解析出任何有效字幕条目。")
    return entries
