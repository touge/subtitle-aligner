"""长音频精度、耗时与显存峰值基准测试脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from subtitle_aligner.settings import get_settings
from subtitle_aligner.core.pipeline import SubtitlePipeline
from subtitle_aligner.core.srt_exporter import export_artifacts
from subtitle_aligner.schemas import AlignRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="运行长音频字幕强制对齐基准测试")
    parser.add_argument("--audio", required=True, help="测试音频路径")
    parser.add_argument("--script", required=True, help="对应原稿文本路径")
    parser.add_argument("--out-dir", default=None, help="产物输出目录（默认输出到测试音频同级目录）")
    parser.add_argument("--low-vram", action="store_true", help="启用 LOW_VRAM_MODE")
    args = parser.parse_args()

    settings = get_settings().model_copy(update={"low_vram_mode": args.low_vram})
    pipeline = SubtitlePipeline(settings=settings)

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    req = AlignRequest(
        mode="align",
        audio_path=Path(args.audio),
        script_text=Path(args.script).read_text(encoding="utf-8"),
        language=settings.aligner_language,
    )
    result = pipeline.run(
        req,
        on_progress=lambda pct, msg: print(f"[{pct:5.1f}%] {msg}", flush=True),
    )
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.audio).resolve().parent
    export_artifacts(result, out_dir)

    report = {
        "summary": result.summary.model_dump(),
        "registry_status": pipeline.registry.status(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
