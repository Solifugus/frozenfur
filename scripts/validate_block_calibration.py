#!/usr/bin/env python3
"""Validate q_proj calibration report structure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    report = json.loads((out_dir / "block_calibration.json").read_text())
    require(report["calibration_version"] == 1, "unsupported calibration version")
    require(report["rows"] > 0, "row count must be positive")
    require(report["hidden_size"] == 576, "unexpected hidden size")
    require(report["tolerance"]["q8_abs"] >= 0, "bad tolerance")
    candidates = report["candidates"]
    require(len(candidates) == 64, "expected 2 activation modes x 2 weight modes x 16 shifts")
    best = report["best"]
    require(best == candidates[0], "best candidate must be first sorted candidate")
    for item in candidates:
        require(0 <= item["shift"] < 16, "candidate shift out of range")
        require(item["count"] == report["rows"], "candidate count mismatch")
        require(len(item["outputs_first16"]) == min(16, report["rows"]), "output preview length mismatch")
        require(len(item["target_first16"]) == min(16, report["rows"]), "target preview length mismatch")
        require(len(item["deltas_first16"]) == min(16, report["rows"]), "delta preview length mismatch")
        require(0 <= item["within_tolerance"] <= item["count"], "bad tolerance count")
        require(item["max_abs_error"] >= 0, "bad max error")
        require(item["mean_abs_error"] >= 0.0, "bad mean error")
    print(f"validated {out_dir / 'block_calibration.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
