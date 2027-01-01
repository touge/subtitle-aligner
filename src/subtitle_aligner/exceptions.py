from __future__ import annotations

from typing import Any


class SubtitleAlignerError(Exception):
    """领域异常基类。"""

    code: str = "SUBTITLE_ALIGNER_ERROR"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AudioFormatError(SubtitleAlignerError):
    code = "AUDIO_FORMAT_ERROR"


class InputValidationError(SubtitleAlignerError):
    code = "INPUT_VALIDATION_ERROR"


class SrtParseError(SubtitleAlignerError):
    code = "SRT_PARSE_ERROR"


class ScriptAudioMismatchError(SubtitleAlignerError):
    code = "SCRIPT_AUDIO_MISMATCH"


class TimelineValidationError(SubtitleAlignerError):
    code = "TIMELINE_VALIDATION_ERROR"


class ModelLoadError(SubtitleAlignerError):
    code = "MODEL_LOAD_ERROR"


class TaskCancelledError(SubtitleAlignerError):
    code = "TASK_CANCELLED"
