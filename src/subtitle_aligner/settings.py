from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

# 默认从项目根目录加载 config.yaml（支持环境变量 SUBTITLE_CONFIG_PATH 覆盖）
_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_config_path() -> Path:
    env_path = os.environ.get("SUBTITLE_CONFIG_PATH")
    if env_path:
        return Path(env_path).resolve()
    cwd_candidate = Path.cwd() / "config.yaml"
    if cwd_candidate.is_file():
        return cwd_candidate.resolve()
    return (_DEFAULT_PROJECT_ROOT / "config.yaml").resolve()


def _resolve_model_path(models_dir: Path, local_dir: str) -> str:
    p = Path(local_dir)
    if p.is_absolute():
        return str(p)
    # 看起来像本地相对目录（优先拼在 paths.models_dir 下）
    candidate = (models_dir / p).resolve()
    if candidate.exists():
        return str(candidate)
    # 若包含 / 且本地不存在，保留给 HF/ModelScope 在线拉取
    if "/" in local_dir and not local_dir.startswith("."):
        return local_dir
    return str(candidate)


class Settings(BaseModel):
    """由项目根目录 config.yaml 驱动的统一配置对象（零 .env / 硬编码依赖）。"""

    project_root: Path = _DEFAULT_PROJECT_ROOT
    config_path: Path = _DEFAULT_PROJECT_ROOT / "config.yaml"

    # server
    subtitle_host: str = "0.0.0.0"
    subtitle_port: int = 7014
    subtitle_work_dir: Path = _DEFAULT_PROJECT_ROOT / "tasks"
    max_concurrent_jobs: int = 1

    # api auth（环境变量 SUBTITLE_API_TOKEN 优先级高于 config.yaml）
    api_token: str = ""

    # cleanup
    cleanup_enabled: bool = True
    cleanup_retention_hours: int = 24
    cleanup_interval_minutes: int = 30
    cleanup_on_startup: bool = True

    # paths & audio
    models_dir: Path = _DEFAULT_PROJECT_ROOT / "models"
    ffmpeg_bin: str = "ffmpeg"
    target_sample_rate: int = 16000

    # models
    aligner_model_id: str = str(_DEFAULT_PROJECT_ROOT / "models" / "qwen3-forced-aligner-0.6b")
    asr_model_id: str = str(_DEFAULT_PROJECT_ROOT / "models" / "qwen3-asr-0.6b")
    aligner_language: str = "Chinese"
    model_device: str = "cuda:0"
    model_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    low_vram_mode: bool = False
    model_idle_ttl_seconds: int = 300

    # chunking
    short_audio_direct_limit_sec: float = 270.0
    chunk_target_sec: float = 210.0
    chunk_max_sec: float = 260.0
    chunk_min_sec: float = 120.0
    min_silence_ms: int = 300
    chunk_overlap_pad_sec: float = 1.0
    min_global_similarity: float = 0.50
    low_chunk_similarity_warn: float = 0.70

    # subtitle
    max_chars_per_line: float = 20.0
    min_chars_per_line: float = 4.0
    pause_split_threshold_sec: float = 0.35
    strip_all_punct: bool = True
    strip_trailing_punct: bool = True
    strip_markdown: bool = True
    strip_bracketed_notes: bool = False
    min_cue_duration_ms: int = 80
    pad_start_ms: int = 80
    pad_end_ms: int = 120
    min_gap_ms: int = 40
    snap_edges: bool = True

    # 原始 YAML 快照，供排查或写入任务目录
    raw_yaml: dict[str, Any] = {}


def load_settings(config_path: str | Path | None = None) -> Settings:
    cfg_path = Path(config_path).resolve() if config_path else resolve_config_path()
    project_root = cfg_path.parent
    raw: dict[str, Any] = {}
    if cfg_path.is_file():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    server = raw.get("server") or {}
    api = raw.get("api") or {}
    cleanup = raw.get("cleanup") or {}
    paths = raw.get("paths") or {}
    audio = raw.get("audio") or {}
    models = raw.get("models") or {}
    aligner_cfg = models.get("aligner") or {}
    asr_cfg = models.get("asr") or {}
    chunking = raw.get("chunking") or {}
    subtitle = raw.get("subtitle") or {}

    models_dir_raw = Path(paths.get("models_dir", "models"))
    models_dir = models_dir_raw if models_dir_raw.is_absolute() else (project_root / models_dir_raw).resolve()

    tasks_dir_raw = Path(server.get("tasks_dir", "tasks"))
    tasks_dir = tasks_dir_raw if tasks_dir_raw.is_absolute() else (project_root / tasks_dir_raw).resolve()

    # 环境变量 SUBTITLE_API_TOKEN 优先级高于 config.yaml
    env_token = os.environ.get("SUBTITLE_API_TOKEN")
    api_token = (env_token if env_token is not None else str(api.get("token", "") or "")).strip()

    aligner_local = str(aligner_cfg.get("local_dir", "qwen3-forced-aligner-0.6b"))
    asr_local = str(asr_cfg.get("local_dir", "qwen3-asr-0.6b"))

    return Settings(
        project_root=project_root,
        config_path=cfg_path,
        subtitle_host=str(server.get("host", "0.0.0.0")),
        subtitle_port=int(server.get("port", 7014)),
        subtitle_work_dir=tasks_dir,
        max_concurrent_jobs=max(1, int(server.get("max_concurrent_jobs", 1))),
        api_token=api_token,
        cleanup_enabled=bool(cleanup.get("enabled", True)),
        cleanup_retention_hours=int(cleanup.get("retention_hours", 24)),
        cleanup_interval_minutes=int(cleanup.get("interval_minutes", 30)),
        cleanup_on_startup=bool(cleanup.get("clean_on_startup", True)),
        models_dir=models_dir,
        ffmpeg_bin=str(paths.get("ffmpeg_bin", "ffmpeg")),
        target_sample_rate=int(audio.get("target_sample_rate", 16000)),
        aligner_model_id=_resolve_model_path(models_dir, aligner_local),
        asr_model_id=_resolve_model_path(models_dir, asr_local),
        aligner_language=str(aligner_cfg.get("language", "Chinese")),
        model_device=str(aligner_cfg.get("device", "cuda:0")),
        model_dtype=str(aligner_cfg.get("dtype", "bfloat16")),  # type: ignore[arg-type]
        low_vram_mode=bool(models.get("low_vram_mode", False)),
        model_idle_ttl_seconds=int(models.get("idle_ttl_seconds", 300)),
        short_audio_direct_limit_sec=float(chunking.get("short_audio_direct_limit_sec", 270.0)),
        chunk_target_sec=float(chunking.get("target_sec", 210.0)),
        chunk_min_sec=float(chunking.get("min_sec", 120.0)),
        chunk_max_sec=float(chunking.get("max_sec", 260.0)),
        min_silence_ms=int(chunking.get("min_silence_ms", 300)),
        chunk_overlap_pad_sec=float(chunking.get("overlap_pad_sec", 1.0)),
        min_global_similarity=float(chunking.get("min_global_similarity", 0.50)),
        low_chunk_similarity_warn=float(chunking.get("low_chunk_similarity_warn", 0.70)),
        max_chars_per_line=float(subtitle.get("max_chars_per_line", 20.0)),
        min_chars_per_line=float(subtitle.get("min_chars_per_line", 4.0)),
        pause_split_threshold_sec=float(subtitle.get("pause_split_threshold_sec", 0.35)),
        strip_all_punct=bool(subtitle.get("strip_all_punct", True)),
        strip_trailing_punct=bool(subtitle.get("strip_trailing_punct", True)),
        strip_markdown=bool(subtitle.get("strip_markdown", True)),
        strip_bracketed_notes=bool(subtitle.get("strip_bracketed_notes", False)),
        min_cue_duration_ms=int(subtitle.get("min_cue_duration_ms", 80)),
        pad_start_ms=int(subtitle.get("pad_start_ms", 80)),
        pad_end_ms=int(subtitle.get("pad_end_ms", 120)),
        min_gap_ms=int(subtitle.get("min_gap_ms", 40)),
        snap_edges=bool(subtitle.get("snap_edges", True)),
        raw_yaml=raw,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
