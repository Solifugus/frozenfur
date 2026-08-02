#!/usr/bin/env python3
"""Validate generated SwiGLU artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_swiglu_slice import swiglu_outputs


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "swiglu_artifact.json").read_text())
    ir = json.loads((out_dir / "swiglu_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported SwiGLU IR version")
    require(ir["op"] == "swiglu_slice", "unexpected SwiGLU op")
    require(artifact["nodes"] == ["gate_proj", "up_proj", "swiglu"], "unexpected SwiGLU nodes")
    require(ir["backend"]["wrapper"] == "swiglu_generated.sv", "unexpected wrapper")
    require(ir["backend"]["testbench"] == "tb_swiglu_generated.sv", "unexpected testbench")
    require(ir["schedule"]["kind"] == "element_parallel_swiglu_lut_multiply", "unexpected schedule")
    require(artifact["placement"]["device"] == "chip1", "SwiGLU should be placed on chip1")
    require(artifact["placement"]["block"] == "block1_mlp", "SwiGLU should be in MLP block")

    dim = artifact["slice"]["dim"]
    require(dim == 1536, "SwiGLU dim must be full intermediate size")
    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "unexpected input width")
    require(numeric["lut_width"] == 16, "unexpected LUT width")
    require(numeric["acc_width"] >= 32, "unexpected accumulator width")
    require(numeric["output_width"] == 8, "unexpected output width")
    require(numeric["lut_shift"] >= 0, "bad LUT shift")

    lut = artifact["activation"]["gate_lut"]
    require(len(lut) == 256, "SwiGLU LUT must have 256 entries")
    vec = artifact["test_vectors"][0]
    require(len(vec["gate_input"]) == dim, "gate input length mismatch")
    require(len(vec["up_input"]) == dim, "up input length mismatch")
    require(len(vec["expected"]) == dim, "expected output length mismatch")
    expected = swiglu_outputs(vec["gate_input"], vec["up_input"], lut, numeric["lut_shift"])
    require(vec["expected"] == expected, "SwiGLU expected output mismatch")

    trace = artifact["trace_context"]
    target = trace["swiglu_checkpoint_q8"]
    deltas = trace["swiglu_expected_delta"]
    require(len(target) == dim, "trace target length mismatch")
    require(len(deltas) == dim, "trace delta length mismatch")
    require(deltas == [out - ref for out, ref in zip(expected, target)], "trace delta mismatch")
    require(trace["swiglu_max_abs_delta"] <= trace["swiglu_tolerance"], "SwiGLU exceeds q8 tolerance")
    require(trace["swiglu_within_abs2"] == dim, "SwiGLU rows outside tolerance")
    print(f"validated {out_dir / 'swiglu_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
