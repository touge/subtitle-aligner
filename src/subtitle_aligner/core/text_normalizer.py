from __future__ import annotations

import re
from dataclasses import dataclass, field

_DIGIT_MAP = {
    "0": "零",
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
}

_UNIT_REPLACEMENTS: list[tuple[str, str]] = [
    ("℃", "摄氏度"),
    ("°C", "摄氏度"),
    ("℉", "华氏度"),
    ("CO₂", "二氧化碳"),
    ("CO2", "CO2"),
    ("m³", "立方米"),
    ("m²", "平方米"),
    ("km/h", "公里每小时"),
    ("‰", "千分之"),
]

_TRAILING_PUNCT_CHARS = set("，。、；：？！…,.!?;:’”」』）】》\"')")
_OPENING_PUNCT_CHARS = set("（【《「『“‘\"'(")

_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_QUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_MD_BOLD_ITALIC_RE = re.compile(r"(\*{1,3}|_{1,3}|~~|`)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BRACKET_NOTE_RE = re.compile(r"[（(][a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü\s\-',.]+[）)]")

# 匹配展示 Token：百分比/千分比、小数、分数、数字、英文词、单个汉字、其余字符
_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?%"
    r"|\d+(?:\.\d+)?‰"
    r"|\d+/\d+"
    r"|\d+(?:\.\d+)?"
    r"|[A-Za-z]+(?:['’][A-Za-z]+)?"
    r"|℃|°C|℉|m³|m²|km/h"
    r"|[\u4e00-\u9fff]"
    r"|\.{3}|…+"
    r"|[^\s]"
)


def _int_to_zh_digits(digits: str) -> str:
    return "".join(_DIGIT_MAP.get(ch, ch) for ch in digits)


def _int_to_zh_number(num_str: str) -> str:
    try:
        import cn2an

        return str(cn2an.an2cn(num_str, "low"))
    except Exception:
        return _int_to_zh_digits(num_str)


def _num_str_to_zh_spoken(num_str: str, next_char: str = "") -> str:
    """将数字/小数/百分比/分数展开为中文口语文本。"""
    if num_str.endswith("%"):
        inner = num_str[:-1]
        return "百分之" + _num_str_to_zh_spoken(inner)
    if num_str.endswith("‰"):
        inner = num_str[:-1]
        return "千分之" + _num_str_to_zh_spoken(inner)
    if "/" in num_str:
        parts = num_str.split("/", 1)
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return f"{_int_to_zh_number(parts[1])}分之{_int_to_zh_number(parts[0])}"
    if "." in num_str:
        int_part, frac_part = num_str.split(".", 1)
        return f"{_int_to_zh_number(int_part)}点{_int_to_zh_digits(frac_part)}"
    if num_str.isdigit():
        # 四位年份逐字读：2027年 -> 二零二七年
        if len(num_str) == 4 and next_char == "年":
            return _int_to_zh_digits(num_str)
        # 前导零号码逐字读
        if len(num_str) > 1 and num_str.startswith("0"):
            return _int_to_zh_digits(num_str)
        return _int_to_zh_number(num_str)
    return num_str


def _is_punct_token(tok: str) -> bool:
    if not tok:
        return True
    if tok in {"℃", "°C", "℉", "m³", "m²", "km/h"}:
        return False
    return all(ch in _TRAILING_PUNCT_CHARS or ch in _OPENING_PUNCT_CHARS or ch in "—–-·/\\|~@#$^&*+=<>" for ch in tok)


def _try_t2s(text: str) -> str:
    try:
        from opencc import OpenCC

        converter = OpenCC("t2s")
        return converter.convert(text)
    except Exception:
        return text


@dataclass
class DisplayToken:
    index: int
    text: str
    spoken: str
    spoken_start: int  # 在 spoken_text 中的起始索引（含）
    spoken_end: int    # 在 spoken_text 中的结束索引（不含）
    leading_punct: str = ""
    trailing_punct: str = ""


@dataclass
class NormalizedTextMap:
    """原稿展示 Token 与朗读文本（TN）之间的双向索引表。"""

    original_text: str
    cleaned_text: str
    spoken_text: str
    tokens: list[DisplayToken] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(t.text) for t in self.tokens)

    @property
    def spoken_char_count(self) -> int:
        return len(self.spoken_text.replace(" ", ""))


def clean_script_text(
    text: str,
    *,
    strip_markdown: bool = True,
    strip_bracketed_notes: bool = False,
) -> str:
    """剥离非口播噪声（Markdown 标记、可选括号注音/英文注解）。"""
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_markdown:
        out = _MD_LINK_RE.sub(r"\1", out)
        out = _MD_HEADING_RE.sub("", out)
        out = _MD_QUOTE_RE.sub("", out)
        out = _MD_BOLD_ITALIC_RE.sub("", out)
    if strip_bracketed_notes:
        out = _BRACKET_NOTE_RE.sub("", out)
    out = re.sub(r"\n{2,}", "\n", out)
    return out.strip()


def _to_spoken_unit(token: str, next_text: str) -> str:
    for src, dst in _UNIT_REPLACEMENTS:
        if token == src:
            return dst
    if token[0].isdigit():
        return _num_str_to_zh_spoken(token, next_text[:1])
    return token


def build_normalized_text_map(
    text: str,
    *,
    strip_markdown: bool = True,
    strip_bracketed_notes: bool = False,
    language: str = "Chinese",
) -> NormalizedTextMap:
    """清洗原稿并构建 display_tokens ↔ spoken_text 双向映射表。"""
    cleaned = clean_script_text(
        text,
        strip_markdown=strip_markdown,
        strip_bracketed_notes=strip_bracketed_notes,
    )
    raw_matches = [m.group(0) for m in _TOKEN_RE.finditer(cleaned)]

    tokens: list[DisplayToken] = []
    spoken_parts: list[str] = []
    cursor = 0
    pending_leading = ""
    is_zh = language.lower().startswith("chin") or language.lower() in {"zh", "cantonese", "yue"}

    for idx, raw in enumerate(raw_matches):
        if _is_punct_token(raw):
            if raw in _OPENING_PUNCT_CHARS:
                pending_leading += raw
            elif tokens:
                tokens[-1].trailing_punct += raw
            else:
                pending_leading += raw
            continue

        next_raw = raw_matches[idx + 1] if idx + 1 < len(raw_matches) else ""
        spoken = _to_spoken_unit(raw, next_raw) if is_zh else raw

        # 中英相邻或英文单词之间保留一个空格，避免连成一个词
        need_space = False
        if spoken_parts:
            prev_last = spoken_parts[-1][-1]
            curr_first = spoken[0]
            if prev_last.isascii() and prev_last.isalnum() and curr_first.isascii() and curr_first.isalnum():
                need_space = True
            elif (
                (prev_last.isascii() and prev_last.isalnum() and not curr_first.isascii())
                or (not prev_last.isascii() and curr_first.isascii() and curr_first.isalnum())
            ):
                need_space = True

        if need_space:
            spoken_parts.append(" ")
            cursor += 1

        start_idx = cursor
        spoken_parts.append(spoken)
        cursor += len(spoken)
        end_idx = cursor

        tokens.append(
            DisplayToken(
                index=len(tokens),
                text=raw,
                spoken=spoken,
                spoken_start=start_idx,
                spoken_end=end_idx,
                leading_punct=pending_leading,
            )
        )
        pending_leading = ""

    return NormalizedTextMap(
        original_text=text,
        cleaned_text=cleaned,
        spoken_text="".join(spoken_parts),
        tokens=tokens,
    )


def normalize_for_matching(text: str, language: str = "Chinese") -> str:
    """将原稿或粗 ASR 文本归一为同口径纯朗读字符流，用于 script_matcher 单调对齐。"""
    tmap = build_normalized_text_map(text, strip_markdown=True, language=language)
    joined = tmap.spoken_text.replace(" ", "").lower()
    if language.lower().startswith("chin") or language.lower() == "zh":
        joined = _try_t2s(joined)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", joined)
