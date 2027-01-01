from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from subtitle_aligner.settings import get_settings
from subtitle_aligner.core.pipeline import SubtitlePipeline
from subtitle_aligner.core.srt_exporter import export_artifacts
from subtitle_aligner.exceptions import SubtitleAlignerError
from subtitle_aligner.schemas import AlignRequest


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    host = args.host or settings.subtitle_host
    port = args.port or settings.subtitle_port
    uvicorn.run("subtitle_aligner.api.app:app", host=host, port=port)
    return 0


def _cmd_doctor() -> int:
    settings = get_settings()
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "config_path": str(settings.config_path),
        "api_auth_enabled": bool(settings.api_token),
        "ffmpeg": shutil.which("ffmpeg"),
        "packages": {},
        "cuda_available": False,
        "gpu_name": None,
        "models_dir": str(settings.models_dir.resolve()),
        "models_present": {},
    }

    pkg_status: dict[str, bool] = {}
    for pkg in ["torch", "qwen_asr", "transformers", "silero_vad", "soundfile", "librosa", "cn2an", "opencc", "fastapi"]:
        pkg_status[pkg] = importlib.util.find_spec(pkg) is not None
    report["packages"] = pkg_status

    if pkg_status.get("torch"):
        import torch

        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report["gpu_name"] = torch.cuda.get_device_name(0)

    models_present: dict[str, bool] = {}
    for key, val in [("aligner", settings.aligner_model_id), ("asr", settings.asr_model_id)]:
        p = Path(val)
        models_present[key] = p.exists() and any(p.glob("*.safetensors"))
    report["models_present"] = models_present

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    settings = get_settings()
    overrides: dict[str, object] = {}
    if args.low_vram:
        overrides["low_vram_mode"] = True
    if args.device:
        overrides["model_device"] = args.device
    if args.aligner_model:
        overrides["aligner_model_id"] = args.aligner_model
    if args.asr_model:
        overrides["asr_model_id"] = args.asr_model
    if overrides:
        settings = settings.model_copy(update=overrides)

    script_text = Path(args.script).read_text(encoding="utf-8") if args.script else None
    srt_text = Path(args.srt).read_text(encoding="utf-8") if args.srt else None

    request = AlignRequest(
        mode=args.mode,
        audio_path=Path(args.audio),
        script_text=script_text,
        srt_text=srt_text,
        language=args.language or settings.aligner_language,
        max_chars_per_line=args.max_chars if args.max_chars is not None else settings.max_chars_per_line,
        min_chars_per_line=args.min_chars if args.min_chars is not None else settings.min_chars_per_line,
        pause_split_threshold_sec=(
            args.pause_split if args.pause_split is not None else settings.pause_split_threshold_sec
        ),
        strip_all_punct=False if args.keep_punct else settings.strip_all_punct,
        strip_trailing_punct=False if args.keep_trailing_punct else settings.strip_trailing_punct,
        strip_markdown=False if args.keep_markdown else settings.strip_markdown,
        strip_bracketed_notes=True if args.strip_bracketed_notes else settings.strip_bracketed_notes,
        min_cue_duration_ms=settings.min_cue_duration_ms,
        pad_start_ms=args.pad_start_ms if args.pad_start_ms is not None else settings.pad_start_ms,
        pad_end_ms=args.pad_end_ms if args.pad_end_ms is not None else settings.pad_end_ms,
        min_gap_ms=args.min_gap_ms if args.min_gap_ms is not None else settings.min_gap_ms,
        snap_edges=False if args.no_snap_edges else settings.snap_edges,
    )

    pipeline = SubtitlePipeline(settings=settings)
    try:
        result = pipeline.run(
            request,
            on_progress=lambda pct, msg: print(f"[{pct:5.1f}%] {msg}", file=sys.stderr, flush=True),
        )
    except SubtitleAlignerError as exc:
        print(json.dumps({"error": exc.code, "message": exc.message, "details": exc.details}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    finally:
        pipeline.registry.unload_all_models()

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.audio).resolve().parent
    srt_path, words_path, summary_path = export_artifacts(result, out_dir)
    print(
        json.dumps(
            {
                "output_srt": str(srt_path),
                "words_json": str(words_path),
                "summary_json": str(summary_path),
                "summary": result.summary.model_dump(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="subtitle-aligner", description="独立字幕生成与强制对齐引擎")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="检查 Python / CUDA / 依赖 / config.yaml / 本地模型权重状态")

    serve_p = sub.add_parser("serve", help="启动 HTTP API 服务（默认读取 config.yaml）")
    serve_p.add_argument("--host", default=None, help="监听地址覆盖")
    serve_p.add_argument("--port", type=int, default=None, help="监听端口覆盖")

    run_p = sub.add_parser("run", help="执行字幕生成或强制对齐")
    run_p.add_argument("--mode", choices=["align", "realign_srt", "transcribe"], required=True)
    run_p.add_argument("--audio", required=True, help="输入音频路径（WAV/MP3/M4A/FLAC）")
    run_p.add_argument("--script", help="align 模式原稿纯文本路径")
    run_p.add_argument("--srt", help="realign_srt 模式旧 SRT 路径")
    run_p.add_argument("--language", default=None, help="对齐/识别语言（默认读取 config.yaml）")
    run_p.add_argument("--max-chars", type=float, default=None, help="单行最大视觉字数（默认读取 config.yaml）")
    run_p.add_argument("--min-chars", type=float, default=None, help="单行最小视觉字数（默认读取 config.yaml）")
    run_p.add_argument("--pause-split", type=float, default=None, help="停顿断行阈值（秒，默认读取 config.yaml）")
    run_p.add_argument("--keep-punct", action="store_true", help="保留字幕标点符号（默认去除全部标点，句中停顿转空格）")
    run_p.add_argument("--keep-trailing-punct", action="store_true", help="保留行尾逗号/句号/顿号/分号")
    run_p.add_argument("--keep-markdown", action="store_true", help="不剥离 Markdown 标记")
    run_p.add_argument("--strip-bracketed-notes", action="store_true", help="剥离括号内注音/英文注解")
    run_p.add_argument("--pad-start-ms", type=int, default=None, help="句首向左空闲区间放宽毫秒数（如 80）")
    run_p.add_argument("--pad-end-ms", type=int, default=None, help="句尾向右空闲区间放宽毫秒数（如 120）")
    run_p.add_argument("--min-gap-ms", type=int, default=None, help="相邻字幕之间至少保留的呼吸间隔毫秒数（如 40）")
    run_p.add_argument("--no-snap-edges", action="store_true", help="关闭首条顶 00:00:00 与末条顶音频末尾")
    run_p.add_argument("--low-vram", action="store_true", help="启用分时复用低显存模式")
    run_p.add_argument("--device", help="推理设备覆盖（如 cuda:0 / cpu）")
    run_p.add_argument("--aligner-model", help="强制对齐模型路径或 HF ID 覆盖")
    run_p.add_argument("--asr-model", help="ASR 模型路径或 HF ID 覆盖")
    run_p.add_argument("--out-dir", default=None, help="产物输出目录（默认输出到输入音频同级目录）")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "doctor":
        sys.exit(_cmd_doctor())
    if args.command == "serve":
        sys.exit(_cmd_serve(args))
    if args.command == "run":
        sys.exit(_cmd_run(args))


if __name__ == "__main__":
    main()
