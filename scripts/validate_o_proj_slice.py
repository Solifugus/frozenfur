#!/usr/bin/env python3
"""Validate generated o_proj slice artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "o_proj_slice_artifact.json").read_text())
    ir = json.loads((out_dir / "o_proj_slice_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported o_proj IR version")
    require(ir["op"] == "o_proj_slice", "unexpected o_proj op")
    require(artifact["nodes"] == ["attention", "o_proj"], "unexpected o_proj nodes")
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["out_dim"]
    require(in_dim == 576, "o_proj input dim must be full hidden size")
    require(0 < out_dim <= 576, "bad o_proj output dim")
    require(ir["shape"]["input_dim"] == in_dim, "input dim mismatch")
    require(ir["shape"]["output_dim"] == out_dim, "output dim mismatch")
    require(
        ir["backend"]["qlinear_engine"] in {"rtl/qlinear_sync_engine.sv", "rtl/qlinear_sync_engine_row_requant.sv"},
        "unexpected qlinear backend",
    )
    require(ir["backend"]["qlinear_weight_storage"] == "readmemh_sync", "unexpected weight storage")

    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "unexpected input width")
    require(numeric["qlinear_weight_width"] == 8, "unexpected weight width")
    require(numeric["qlinear_output_width"] == 8, "unexpected output width")
    require(numeric["qlinear_acc_width"] >= 32, "unexpected accumulator width")
    require(numeric["qlinear_requant_multiplier"] > 0, "bad requant multiplier")
    require(numeric["qlinear_shift"] >= 0, "bad requant shift")
    require(
        numeric["qlinear_requantization"] in {"global_fixed_point_mul_shift", "per_row_fixed_point_mul_shift"},
        "unexpected requantization mode",
    )

    weights = artifact["weights"]["o_proj_q8"]
    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == in_dim, "input vector length mismatch")
    require(len(weights) == out_dim, "weight row count mismatch")
    require(all(len(row) == in_dim for row in weights), "weight column count mismatch")
    require(len(vec["accumulators"]) == out_dim, "accumulator count mismatch")
    expected_acc = [sum(xval * wval for xval, wval in zip(vec["input"], row)) for row in weights]
    require(vec["accumulators"] == expected_acc, "accumulator mismatch")
    if numeric["qlinear_requantization"] == "per_row_fixed_point_mul_shift":
        require(ir["backend"]["qlinear_engine"] == "rtl/qlinear_sync_engine_row_requant.sv", "expected row-requant backend")
        per_row = artifact["requantization"]["per_row"]
        require(len(per_row) == out_dim, "per-row requantizer length mismatch")
        expected = [
            requantize_signed(value, per_row[row]["multiplier"], per_row[row]["shift"], 8)
            for row, value in enumerate(vec["accumulators"])
        ]
    else:
        require(ir["backend"]["qlinear_engine"] == "rtl/qlinear_sync_engine.sv", "expected global qlinear backend")
        expected = [
            requantize_signed(value, numeric["qlinear_requant_multiplier"], numeric["qlinear_shift"], 8)
            for value in vec["accumulators"]
        ]
    require(vec["expected"] == expected, "expected output mismatch")

    trace = artifact["trace_context"]
    require(len(trace["o_proj_checkpoint_q8_first"]) == out_dim, "trace target length mismatch")
    require(len(trace["o_proj_expected_delta"]) == out_dim, "trace delta length mismatch")
    require(trace["o_proj_checkpoint_scale"] > 0.0, "trace scale must be positive")
    require(trace["o_proj_max_abs_delta"] >= 0, "trace max delta must be non-negative")
    require(trace["o_proj_mean_abs_delta"] >= 0.0, "trace mean delta must be non-negative")
    require(0 <= trace["o_proj_within_abs2"] <= out_dim, "trace tolerance count out of range")
    print(f"validated {out_dir / 'o_proj_slice_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
