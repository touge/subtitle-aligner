from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

SubtitleMode = Literal["align", "realign_srt", "transcribe"]
TaskStatus = Literal["queued", "running", "cancelling", "cancelled", "completed", "failed"]


class WordTimestamp(BaseModel):
    """单个展示 Token（汉字 / 英文词 / 数字串）的物理时间戳。"""

    index: int
    text: str
    spoken: str
    start_sec: float
    end_sec: float
    trailing_punct: str = ""
    interpolated: bool = False
    repaired_duration: bool = False


class RawAlignedToken(BaseModel):
    """模型原始返回的单个对齐词/字时间戳。"""

    text: str
    start_sec: float
    end_sec: float


class SubtitleCue(BaseModel):
    """单条标准 SRT 字幕条目。"""

    index: int
    start_ms: int
    end_ms: int
    text: str


class AlignmentWarning(BaseModel):
    """透明暴露的对齐风险警告（绝不静默吞掉异常）。"""

    chunk_index: int
    start_sec: float
    end_sec: float
    code: str
    message: str


class AlignRequest(BaseModel):
    """统一管线执行请求。"""

    mode: SubtitleMode
    audio_path: Path
    script_text: str | None = None
    srt_text: str | None = None
    language: str = "Chinese"
    max_chars_per_line: float = 20.0
    min_chars_per_line: float = 4.0
    pause_split_threshold_sec: float = 0.35
    strip_all_punct: bool = True
    strip_trailing_punct: bool = True
    strip_markdown: bool = True
    strip_bracketed_notes: bool = False
    min_cue_duration_ms: int = 80
    pad_start_ms: int = 0
    pad_end_ms: int = 0
    min_gap_ms: int = 0
    snap_edges: bool = True


class AlignSummary(BaseModel):
    """单次任务量化摘要指标。"""

    mode: SubtitleMode
    language: str
    audio_duration_sec: float
    cue_count: int
    char_count: int
    normalized_char_count: int
    chunk_count: int
    first_cue_start_sec: float
    last_cue_end_sec: float
    avg_cps: float
    max_line_chars: int
    alignment_coverage: float
    zero_duration_repaired_count: int = 0
    forced_cut_count: int = 0
    asr_mean_similarity: float | None = None
    model_versions: dict[str, str] = Field(default_factory=dict)
    elapsed_sec: float
    alignment_warnings: list[AlignmentWarning] = Field(default_factory=list)


class AlignResult(BaseModel):
    """管线完整输出。"""

    cues: list[SubtitleCue]
    words: list[WordTimestamp]
    srt_content: str
    summary: AlignSummary
