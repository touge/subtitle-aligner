"""一键下载 Qwen3-ForcedAligner-0.6B 与 Qwen3-ASR-0.6B 到项目 models/ 目录。"""

from __future__ import annotations

import argparse
from pathlib import Path

MODELS = {
    "aligner": ("Qwen/Qwen3-ForcedAligner-0.6B", "qwen3-forced-aligner-0.6b"),
    "asr": ("Qwen/Qwen3-ASR-0.6B", "qwen3-asr-0.6b"),
    "asr-1.7b": ("Qwen/Qwen3-ASR-1.7B", "qwen3-asr-1.7b"),
}


def download_one(repo_id: str, local_dir: Path, source: str) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo_id} -> {local_dir} (source={source})", flush=True)
    if source == "modelscope":
        from modelscope import snapshot_download

        snapshot_download(model_id=repo_id, local_dir=str(local_dir))
    elif source == "huggingface":
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo_id, local_dir=str(local_dir), local_dir_use_symlinks=False)
    else:
        raise ValueError(f"Unsupported source: {source}")
    print(f"[done] {repo_id}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载字幕对齐与识别模型到本地 models/ 目录")
    parser.add_argument(
        "--source",
        choices=["modelscope", "huggingface"],
        default="modelscope",
        help="下载源（国内推荐 modelscope）",
    )
    parser.add_argument(
        "--models-dir",
        default="./models",
        help="本地权重根目录（默认 ./models）",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=list(MODELS.keys()),
        default=["aligner", "asr"],
        help="要下载的模型键名（默认 aligner asr）",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    for key in args.targets:
        repo_id, folder_name = MODELS[key]
        download_one(repo_id, models_dir / folder_name, args.source)


if __name__ == "__main__":
    main()
