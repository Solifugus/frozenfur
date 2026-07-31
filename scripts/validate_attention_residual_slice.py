#!/usr/bin/env python3
"""Validate generated attention residual add artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed
from export_block_trace import deterministic_hidden
from export_o_proj_slice import stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "attention_residual_artifact.json").read_text())
    ir = json.loads((out_dir / "attention_residual_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported residual IR version")
    require(ir["op"] == "attention_residual_slice", "unexpected residual op")
    require(artifact["nodes"] == ["o_proj", "attn_residual"], "unexpected residual nodes")

    dim = artifact["slice"]["dim"]
    require(dim == 576, "attention residual must be full hidden size")
    require(ir["shape"]["dim"] == dim, "residual dim mismatch")
    require(ir["backend"]["wrapper"] == "attention_residual_generated.sv", "unexpected wrapper")
    require(ir["backend"]["testbench"] == "tb_attention_residual_generated.sv", "unexpected testbench")
    require(ir["schedule"]["kind"] == "element_parallel_saturating_residual_add", "unexpected schedule kind")

    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "unexpected input width")
    require(numeric["output_width"] == 8, "unexpected output width")
    require(numeric["acc_width"] >= 24, "unexpected accumulator width")
    require(numeric["hidden_input_scale"] > 0.0, "hidden scale must be positive")
    require(numeric["o_proj_checkpoint_scale"] > 0.0, "o_proj scale must be positive")
    require(numeric["attn_residual_checkpoint_scale"] > 0.0, "residual scale must be positive")

    req = numeric["requantizer"]
    require(req["kind"] == "two_input_fixed_point_mul_shift_saturating_add", "unexpected residual requantizer")
    require(req["hidden_multiplier"] > 0, "bad hidden multiplier")
    require(req["o_proj_multiplier"] > 0, "bad o_proj multiplier")
    require(req["shift"] >= 0, "bad residual shift")

    vec = artifact["test_vectors"][0]
    require(len(vec["hidden_input"]) == dim, "hidden vector length mismatch")
    require(len(vec["o_proj_input"]) == dim, "o_proj vector length mismatch")
    require(len(vec["expected"]) == dim, "expected vector length mismatch")
    deterministic = [int(round(value * 128.0)) for value in deterministic_hidden(dim).tolist()]
    require(vec["hidden_input"] == deterministic, "hidden input mismatch")

    expected = [
        requantize_signed(
            req["hidden_multiplier"] * hval + req["o_proj_multiplier"] * oval,
            1,
            req["shift"],
            numeric["output_width"],
        )
        for hval, oval in zip(vec["hidden_input"], vec["o_proj_input"])
    ]
    require(vec["expected"] == expected, "residual expected output mismatch")

    trace = artifact["trace_context"]
    target = trace["attn_residual_checkpoint_q8"]
    deltas = trace["attn_residual_expected_delta"]
    require(len(target) == dim, "trace target length mismatch")
    require(len(deltas) == dim, "trace delta length mismatch")
    require(deltas == [out - ref for out, ref in zip(expected, target)], "trace delta mismatch")
    tolerance = trace["attn_residual_tolerance"]
    expected_stats = stats(expected, target, tolerance)
    require(trace["attn_residual_max_abs_delta"] == expected_stats["max_abs_error"], "trace max mismatch")
    require(trace["attn_residual_mean_abs_delta"] == expected_stats["mean_abs_error"], "trace mean mismatch")
    require(trace["attn_residual_within_abs2"] == expected_stats["within_tolerance"], "trace tolerance mismatch")
    require(trace["attn_residual_max_abs_delta"] <= tolerance, "residual exceeds q8 tolerance")
    print(f"validated {out_dir / 'attention_residual_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
