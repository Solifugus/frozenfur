#!/usr/bin/env python3
"""Validate generated final MLP residual artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed
from export_o_proj_slice import stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "mlp_residual_artifact.json").read_text())
    ir = json.loads((out_dir / "mlp_residual_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported MLP residual IR version")
    require(ir["op"] == "mlp_residual_slice", "unexpected MLP residual op")
    require(artifact["nodes"] == ["attn_residual", "down_proj", "mlp_residual"], "unexpected MLP residual nodes")
    require(ir["backend"]["wrapper"] == "mlp_residual_generated.sv", "unexpected wrapper")
    require(ir["backend"]["testbench"] == "tb_mlp_residual_generated.sv", "unexpected testbench")
    require(ir["schedule"]["kind"] == "element_parallel_saturating_mlp_residual_add", "unexpected schedule")
    require(artifact["placement"]["device"] == "chip1", "MLP residual should be placed on chip1")
    require(artifact["placement"]["block"] == "block1_mlp", "MLP residual should be in MLP block")

    dim = artifact["slice"]["dim"]
    require(dim == 576, "MLP residual must be full hidden size")
    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "unexpected input width")
    require(numeric["output_width"] == 8, "unexpected output width")
    require(numeric["acc_width"] >= 24, "unexpected accumulator width")
    req = numeric["requantizer"]
    require(req["kind"] == "two_input_fixed_point_mul_shift_saturating_add", "bad residual requantizer")
    require(req["hidden_multiplier"] > 0, "bad attention multiplier")
    require(req["o_proj_multiplier"] > 0, "bad down multiplier")
    require(req["shift"] >= 0, "bad residual shift")

    vec = artifact["test_vectors"][0]
    require(len(vec["attn_residual_input"]) == dim, "attention residual input length mismatch")
    require(len(vec["down_proj_input"]) == dim, "down_proj input length mismatch")
    require(len(vec["expected"]) == dim, "expected vector length mismatch")
    expected = [
        requantize_signed(req["hidden_multiplier"] * aval + req["o_proj_multiplier"] * dval, 1, req["shift"], numeric["output_width"])
        for aval, dval in zip(vec["attn_residual_input"], vec["down_proj_input"])
    ]
    require(vec["expected"] == expected, "MLP residual expected output mismatch")

    trace = artifact["trace_context"]
    target = trace["hidden_out_checkpoint_q8"]
    deltas = trace["hidden_out_expected_delta"]
    require(len(target) == dim, "trace target length mismatch")
    require(len(deltas) == dim, "trace delta length mismatch")
    require(deltas == [out - ref for out, ref in zip(expected, target)], "trace delta mismatch")
    expected_stats = stats(expected, target, trace["hidden_out_tolerance"])
    require(trace["hidden_out_max_abs_delta"] == expected_stats["max_abs_error"], "trace max mismatch")
    require(trace["hidden_out_mean_abs_delta"] == expected_stats["mean_abs_error"], "trace mean mismatch")
    require(trace["hidden_out_within_tolerance"] == expected_stats["within_tolerance"], "trace tolerance mismatch")
    require(trace["hidden_out_max_abs_delta"] <= trace["hidden_out_tolerance"], "MLP residual exceeds final tolerance")
    print(f"validated {out_dir / 'mlp_residual_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
