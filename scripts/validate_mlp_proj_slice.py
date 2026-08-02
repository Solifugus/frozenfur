#!/usr/bin/env python3
"""Validate generated MLP gate/up projection artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed


PROJECTIONS = ("gate_proj", "up_proj")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "mlp_proj_slice_artifact.json").read_text())
    ir = json.loads((out_dir / "mlp_proj_slice_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported MLP projection IR version")
    require(ir["op"] == "mlp_proj_slice", "unexpected MLP projection op")
    require(artifact["nodes"] == ["mlp_norm", "gate_proj", "up_proj"], "unexpected MLP projection nodes")
    require(ir["backend"]["qlinear_engine"] == "rtl/qlinear_sync_engine.sv", "unexpected qlinear backend")
    require(ir["backend"]["qlinear_weight_storage"] == "readmemh_sync", "unexpected weight storage")
    require(ir["schedule"]["kind"] == "serial_gate_then_up_projection", "unexpected schedule")
    require(artifact["placement"]["device"] == "chip1", "MLP projections should be placed on chip1")
    require(artifact["placement"]["block"] == "block1_mlp", "MLP projections should be in MLP block")

    in_dim = artifact["slice"]["in_dim"]
    rows = artifact["slice"]["rows_per_projection"]
    require(in_dim == 576, "MLP projection input dim must be full hidden size")
    require(0 < rows <= 1536, "bad projection row count")
    require(artifact["slice"]["output_dim"] == rows * len(PROJECTIONS), "bad output dim")
    require(ir["shape"]["input_dim"] == in_dim, "input dim mismatch")
    require(ir["shape"]["output_dim"] == artifact["slice"]["output_dim"], "output dim mismatch")

    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "unexpected input width")
    require(numeric["qlinear_weight_width"] == 8, "unexpected weight width")
    require(numeric["qlinear_output_width"] == 8, "unexpected output width")
    require(numeric["qlinear_acc_width"] >= 32, "unexpected accumulator width")

    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == in_dim, "input length mismatch")
    combined = []
    for projection in PROJECTIONS:
        weights = artifact["weights"][projection]
        require(len(weights) == rows, f"{projection} weight row count mismatch")
        require(all(len(row) == in_dim for row in weights), f"{projection} weight column count mismatch")
        accumulators = vec["accumulators"][projection]
        biases = artifact["biases"][projection]
        require(len(accumulators) == rows, f"{projection} accumulator count mismatch")
        require(len(biases) == rows, f"{projection} bias count mismatch")
        expected_acc = [sum(xval * wval for xval, wval in zip(vec["input"], row)) for row in weights]
        require(accumulators == expected_acc, f"{projection} accumulator mismatch")

        req = artifact["requantization"][projection]
        require(req["kind"] == "fixed_point_mul_shift_saturating_cast", f"{projection} bad requantizer")
        require(req["multiplier"] > 0, f"{projection} bad multiplier")
        require(req["shift"] >= 0, f"{projection} bad shift")
        expected = [
            requantize_signed(value + bias, req["multiplier"], req["shift"], numeric["qlinear_output_width"])
            for value, bias in zip(accumulators, biases)
        ]
        require(vec[f"{projection.split('_')[0]}_expected"] == expected, f"{projection} expected output mismatch")
        combined.extend(expected)

        trace = artifact["trace_context"][projection]
        require(len(trace["expected_delta"]) == rows, f"{projection} trace delta length mismatch")
        require(trace["checkpoint_scale"] > 0.0, f"{projection} trace scale must be positive")
        require(trace["max_abs_delta"] >= 0, f"{projection} trace max must be non-negative")
        require(trace["mean_abs_delta"] >= 0.0, f"{projection} trace mean must be non-negative")
        require(trace["max_abs_delta"] <= trace["tolerance"], f"{projection} exceeds q8 tolerance")
        require(trace["within_abs2"] == rows, f"{projection} rows outside tolerance")

    require(vec["expected"] == combined, "combined output mismatch")
    print(f"validated {out_dir / 'mlp_proj_slice_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
