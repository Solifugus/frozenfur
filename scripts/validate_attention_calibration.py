#!/usr/bin/env python3
"""Validate generated attention calibration report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    report = json.loads((out_dir / "attention_calibration.json").read_text())
    require(report["calibration_version"] == 1, "unsupported calibration version")
    shape = report["shape"]
    require(shape["head_dim"] == 64, "unexpected head_dim")
    require(shape["attention_heads"] == 9, "unexpected attention head count")
    require(shape["kv_heads"] == 3, "unexpected KV head count")
    require(shape["attention_rows"] == 576, "unexpected attention row count")
    require(report["tolerance"]["q8_abs"] == 2, "unexpected tolerance")
    current = report["current"]
    best = report["best_output_requantizer"]
    require(current["count"] == 576, "current count mismatch")
    require(best["count"] == 576, "best count mismatch")
    require(best["requantizer"] == "fixed_point_mul_shift", "unexpected requantizer")
    require(best["multiplier"] > 0, "bad multiplier")
    require(0 <= best["shift"] < 16, "bad shift")
    require(best["mean_abs_error"] <= current["mean_abs_error"], "best should not be worse than current")
    require(best["max_abs_error"] <= current["max_abs_error"], "best max error should not be worse than current")
    require(len(report["per_output_head"]) == 9, "expected 9 output head summaries")
    require(len(report["per_kv_head"]) == 3, "expected 3 KV head summaries")
    require(len(report["candidates_preview"]) == 16, "expected candidate preview")
    for item in report["per_output_head"]:
        require(item["count"] == 64, "output head count mismatch")
    for item in report["per_kv_head"]:
        require(item["count"] == 192, "KV head count mismatch")
    print(f"validated {out_dir / 'attention_calibration.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
