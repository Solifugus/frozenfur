#!/usr/bin/env python3
"""Validate generated o_proj calibration report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    report = json.loads((out_dir / "o_proj_calibration.json").read_text())
    require(report["calibration_version"] == 1, "unsupported calibration version")
    shape = report["shape"]
    require(shape["input_dim"] == 576, "unexpected input dim")
    require(shape["output_dim"] == 576, "unexpected output dim")
    require(report["tolerance"]["q8_abs"] == 2, "unexpected tolerance")
    require(report["search"]["max_shift"] == 24, "unexpected max shift")
    require(report["search"]["max_multiplier"] == 4095, "unexpected max multiplier")

    current = report["current_global_requantizer"]
    best = report["best_per_row_requantizer"]
    require(current["count"] == 576, "current count mismatch")
    require(best["count"] == 576, "best count mismatch")
    require(best["mean_abs_error"] <= current["mean_abs_error"], "per-row mean should not be worse")
    require(best["max_abs_error"] <= current["max_abs_error"], "per-row max should not be worse")
    require(best["within_tolerance"] >= current["within_tolerance"], "per-row tolerance count should improve")
    require(best["unique_requantizers"] > 1, "expected multiple per-row requantizers")
    require(len(report["per_row_preview"]) == 32, "expected per-row preview")
    require(len(report["per_row_requantizers"]) == 576, "expected full per-row table")
    for row, item in enumerate(report["per_row_requantizers"]):
        require(item["row"] == row, "per-row table order mismatch")
        require(item["kind"] == "fixed_point_mul_shift_saturating_cast", "bad per-row requantizer kind")
        require(item["multiplier"] > 0, "bad per-row multiplier")
        require(0 <= item["shift"] <= report["search"]["max_shift"], "bad per-row shift")
        require(item["abs_error"] >= 0, "bad per-row abs error")
    print(f"validated {out_dir / 'o_proj_calibration.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
