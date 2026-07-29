#!/usr/bin/env python3
"""Download the minimal checkpoint files needed for tensor export."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--local-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf-cache"))
    args = parser.parse_args()

    args.local_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=args.local_dir,
        cache_dir=args.cache_dir,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "*.safetensors",
        ],
    )
    print(path)


if __name__ == "__main__":
    main()
