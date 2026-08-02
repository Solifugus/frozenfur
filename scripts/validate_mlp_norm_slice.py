#!/usr/bin/env python3
"""Validate generated post-attention RMSNorm artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed
from export_o_proj_slice import stats
from export_rmsnorm import rmsnorm_reference


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "mlp_norm_artifact.json").read_text())
    ir = json.loads((out_dir / "mlp_norm_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported mlp_norm IR version")
    require(ir["op"] == "mlp_norm_slice", "unexpected mlp_norm op")
    require(artifact["nodes"] == ["attn_residual", "mlp_norm"], "unexpected mlp_norm nodes")

    dim = artifact["slice"]["dim"]
    require(dim == 576, "mlp_norm must be full hidden size")
    require(ir["shape"]["dim"] == dim, "mlp_norm dim mismatch")
    require(ir["backend"]["engine"] == "rtl/rmsnorm_serial_engine.sv", "unexpected engine")
    require(ir["backend"]["wrapper"] == "mlp_norm_generated.sv", "unexpected wrapper")
    require(ir["backend"]["testbench"] == "tb_mlp_norm_generated.sv", "unexpected testbench")
    require(ir["schedule"]["kind"] == "serial_rmsnorm_then_q8_requantize", "unexpected schedule kind")
    require(artifact["placement"]["device"] == "chip1", "mlp_norm should be placed on chip1")
    require(artifact["placement"]["block"] == "block1_mlp", "mlp_norm should be in MLP block")

    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "unexpected input width")
    require(numeric["weight_width"] == 16, "unexpected weight width")
    require(numeric["raw_output_width"] == 16, "unexpected raw output width")
    require(numeric["output_width"] == 8, "unexpected output width")
    require(numeric["acc_width"] >= 48, "unexpected accumulator width")
    require(numeric["eps"] == 1, "unexpected fixed-point eps")
    require(numeric["attn_residual_checkpoint_scale"] > 0.0, "bad residual scale")
    require(numeric["mlp_norm_checkpoint_scale"] > 0.0, "bad mlp_norm scale")

    req = numeric["output_requantizer"]
    require(req["kind"] == "fixed_point_mul_shift", "unexpected requantizer")
    require(req["multiplier"] > 0, "bad multiplier")
    require(req["shift"] >= 0, "bad shift")

    vec = artifact["test_vectors"][0]
    require(len(artifact["weights_q8"]) == dim, "weight length mismatch")
    require(len(vec["input"]) == dim, "input vector length mismatch")
    require(len(vec["raw_rmsnorm"]) == dim, "raw vector length mismatch")
    require(len(vec["expected"]) == dim, "expected vector length mismatch")

    raw = rmsnorm_reference(vec["input"], artifact["weights_q8"], numeric["eps"])
    require(vec["raw_rmsnorm"] == raw, "raw RMSNorm mismatch")
    expected = [requantize_signed(value, req["multiplier"], req["shift"], numeric["output_width"]) for value in raw]
    require(vec["expected"] == expected, "requantized expected output mismatch")

    trace = artifact["trace_context"]
    target = trace["mlp_norm_checkpoint_q8"]
    deltas = trace["mlp_norm_expected_delta"]
    require(len(target) == dim, "trace target length mismatch")
    require(len(deltas) == dim, "trace delta length mismatch")
    require(deltas == [out - ref for out, ref in zip(expected, target)], "trace delta mismatch")
    tolerance = trace["mlp_norm_tolerance"]
    expected_stats = stats(expected, target, tolerance)
    require(trace["mlp_norm_max_abs_delta"] == expected_stats["max_abs_error"], "trace max mismatch")
    require(trace["mlp_norm_mean_abs_delta"] == expected_stats["mean_abs_error"], "trace mean mismatch")
    require(trace["mlp_norm_within_abs2"] == expected_stats["within_tolerance"], "trace tolerance mismatch")
    require(trace["mlp_norm_max_abs_delta"] <= tolerance, "mlp_norm exceeds q8 tolerance")
    print(f"validated {out_dir / 'mlp_norm_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
