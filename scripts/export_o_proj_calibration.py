#!/usr/bin/env python3
"""Export calibration diagnostics for generated o_proj output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed
from export_o_proj_slice import stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def candidate_multipliers(acc: int, target: int, shift: int, max_multiplier: int) -> list[int]:
    if acc == 0:
        return [1]
    ideal = int(round((target * (1 << shift)) / acc))
    values = {1, max_multiplier}
    for delta in range(-4, 5):
        candidate = ideal + delta
        if 1 <= candidate <= max_multiplier:
            values.add(candidate)
    return sorted(values)


def best_single_requantizer(acc: int, target: int, bits: int, max_shift: int, max_multiplier: int) -> dict:
    best = None
    for shift in range(max_shift + 1):
        for multiplier in candidate_multipliers(acc, target, shift, max_multiplier):
            output = requantize_signed(acc, multiplier, shift, bits)
            item = {
                "kind": "fixed_point_mul_shift_saturating_cast",
                "multiplier": multiplier,
                "shift": shift,
                "output": output,
                "target": target,
                "delta": output - target,
                "abs_error": abs(output - target),
            }
            if best is None or (item["abs_error"], item["shift"], item["multiplier"]) < (
                best["abs_error"],
                best["shift"],
                best["multiplier"],
            ):
                best = item
    require(best is not None, "no per-row requantizer candidate")
    return best


def build_report(o_proj_dir: Path) -> dict:
    artifact = json.loads((o_proj_dir / "o_proj_slice_artifact.json").read_text())
    vec = artifact["test_vectors"][0]
    accumulators = vec["accumulators"]
    current = vec["expected"]
    target = artifact["trace_context"]["o_proj_checkpoint_q8_first"]
    tolerance = artifact["trace_context"]["o_proj_tolerance"]
    require(len(accumulators) == len(target), "accumulator/target length mismatch")
    require(len(current) == len(target), "current/target length mismatch")

    max_shift = 24
    max_multiplier = 4095
    per_row = [
        {
            "row": row,
            **best_single_requantizer(acc, ref, 8, max_shift, max_multiplier),
        }
        for row, (acc, ref) in enumerate(zip(accumulators, target))
    ]
    per_row_outputs = [item["output"] for item in per_row]
    current_stats = stats(current, target, tolerance)
    per_row_stats = stats(per_row_outputs, target, tolerance)
    max_error_rows = [
        {
            "row": idx,
            "current": current[idx],
            "per_row": per_row_outputs[idx],
            "target": target[idx],
            "current_delta": current[idx] - target[idx],
            "per_row_delta": per_row_outputs[idx] - target[idx],
            "accumulator": accumulators[idx],
        }
        for idx in range(len(target))
        if abs(current[idx] - target[idx]) == current_stats["max_abs_error"]
    ]

    return {
        "calibration_version": 1,
        "name": "smollm2.block0.o_proj.calibration",
        "source_o_proj": str(o_proj_dir / "o_proj_slice_ir.json"),
        "shape": {
            "input_dim": artifact["slice"]["in_dim"],
            "output_dim": artifact["slice"]["out_dim"],
        },
        "tolerance": {
            "q8_abs": tolerance,
            "source": "block_trace.json:tolerance_contract.activation_q8_abs",
        },
        "search": {
            "max_shift": max_shift,
            "max_multiplier": max_multiplier,
        },
        "current_global_requantizer": {
            "kind": "fixed_point_mul_shift_saturating_cast",
            "multiplier": artifact["numeric"]["qlinear_requant_multiplier"],
            "shift": artifact["numeric"]["qlinear_shift"],
            **current_stats,
        },
        "best_per_row_requantizer": {
            **per_row_stats,
            "unique_requantizers": len({(item["multiplier"], item["shift"]) for item in per_row}),
        },
        "max_error_rows": max_error_rows[:16],
        "per_row_preview": per_row[:32],
        "per_row_requantizers": per_row,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--o-proj-dir", type=Path, default=Path("generated/smollm2_block_o_proj_full"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_o_proj_calibration"))
    args = parser.parse_args()

    report = build_report(args.o_proj_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "o_proj_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    current = report["current_global_requantizer"]
    best = report["best_per_row_requantizer"]
    print(f"wrote {args.out_dir}")
    print(
        "current="
        f"mae={current['mean_abs_error']:.6g} max={current['max_abs_error']} "
        f"within={current['within_tolerance']}/{current['count']}"
    )
    print(
        "per_row="
        f"mae={best['mean_abs_error']:.6g} max={best['max_abs_error']} "
        f"within={best['within_tolerance']}/{best['count']} "
        f"unique={best['unique_requantizers']}"
    )


if __name__ == "__main__":
    main()
