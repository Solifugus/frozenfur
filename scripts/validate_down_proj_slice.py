#!/usr/bin/env python3
"""Validate generated down projection artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "down_proj_artifact.json").read_text())
    ir = json.loads((out_dir / "down_proj_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported down_proj IR version")
    require(ir["op"] == "down_proj_slice", "unexpected down_proj op")
    require(artifact["nodes"] == ["swiglu", "down_proj"], "unexpected down_proj nodes")
    require(ir["backend"]["qlinear_engine"] == "rtl/qlinear_sync_engine.sv", "unexpected qlinear backend")
    require(ir["backend"]["qlinear_weight_storage"] == "readmemh_sync", "unexpected weight storage")
    require(artifact["placement"]["device"] == "chip1", "down_proj should be placed on chip1")
    require(artifact["placement"]["block"] == "block1_mlp", "down_proj should be in MLP block")

    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["out_dim"]
    require(in_dim == 1536, "down_proj input dim must be full intermediate size")
    require(out_dim == 576, "down_proj output dim must be hidden size")

    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "unexpected input width")
    require(numeric["qlinear_weight_width"] == 8, "unexpected weight width")
    require(numeric["qlinear_output_width"] == 8, "unexpected output width")
    require(numeric["qlinear_acc_width"] >= 32, "unexpected accumulator width")
    req = artifact["requantization"]
    require(req["kind"] == "fixed_point_mul_shift_saturating_cast", "bad requantizer")
    require(req["multiplier"] > 0, "bad multiplier")
    require(req["shift"] >= 0, "bad shift")

    vec = artifact["test_vectors"][0]
    weights = artifact["weights"]["down_proj_q8"]
    biases = artifact["biases"]
    require(len(vec["input"]) == in_dim, "input length mismatch")
    require(len(weights) == out_dim, "weight row count mismatch")
    require(all(len(row) == in_dim for row in weights), "weight column count mismatch")
    require(len(vec["accumulators"]) == out_dim, "accumulator count mismatch")
    require(len(biases) == out_dim, "bias count mismatch")
    expected_acc = [sum(xval * wval for xval, wval in zip(vec["input"], row)) for row in weights]
    require(vec["accumulators"] == expected_acc, "accumulator mismatch")
    expected = [
        requantize_signed(value + bias, req["multiplier"], req["shift"], numeric["qlinear_output_width"])
        for value, bias in zip(vec["accumulators"], biases)
    ]
    require(vec["expected"] == expected, "expected output mismatch")

    trace = artifact["trace_context"]
    target = trace["down_proj_checkpoint_q8"]
    deltas = trace["down_proj_expected_delta"]
    require(len(target) == out_dim, "trace target length mismatch")
    require(len(deltas) == out_dim, "trace delta length mismatch")
    require(deltas == [out - ref for out, ref in zip(expected, target)], "trace delta mismatch")
    require(trace["down_proj_max_abs_delta"] <= trace["down_proj_tolerance"], "down_proj exceeds q8 tolerance")
    require(trace["down_proj_within_abs2"] == out_dim, "down_proj rows outside tolerance")
    print(f"validated {out_dir / 'down_proj_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
