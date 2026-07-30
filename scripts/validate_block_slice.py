#!/usr/bin/env python3
"""Validate the first generated transformer-block RTL slice artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "block_slice_artifact.json").read_text())
    ir = json.loads((out_dir / "block_slice_ir.json").read_text())

    require(ir["ir_version"] == 1, "unsupported block slice IR version")
    require(ir["op"] == "block_slice", "unexpected block slice op")
    require(artifact["nodes"] == ["attn_norm", "q_proj"], "unexpected slice nodes")
    require(ir["source"]["nodes"] == artifact["nodes"], "source node mismatch")
    require(artifact["slice"]["dimension_slice"] is True, "first slice must be marked dimension-sliced")
    require(isinstance(artifact["slice"]["full_input_rows"], bool), "full_input_rows must be bool")
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["out_dim"]
    require(artifact["slice"]["in_dim"] == ir["shape"]["input_dim"], "input dim mismatch")
    require(artifact["slice"]["out_dim"] == ir["shape"]["output_dim"], "output dim mismatch")
    require(artifact["slice"]["weight_scale_rows"] >= out_dim, "weight scale rows must cover output rows")
    require(artifact["placement"] == ir["placement"], "placement mismatch")
    require(artifact["placement"]["block"] == "block0_attention", "slice must stay in attention block")
    require(artifact["placement"]["device"] == "chip0", "slice must stay on chip0")
    require(ir["backend"]["rms_engine"] == "rtl/rmsnorm_serial_engine.sv", "unexpected RMS backend")
    require(ir["backend"]["qlinear_weight_storage"] in {"case", "memory_array", "synchronous_rom", "readmemh_sync"}, "unexpected qlinear weight storage")
    if ir["backend"]["qlinear_weight_storage"] in {"synchronous_rom", "readmemh_sync"}:
        require(ir["backend"]["qlinear_engine"] == "rtl/qlinear_sync_engine.sv", "unexpected synchronous qlinear backend")
    else:
        require(ir["backend"]["qlinear_engine"] == "rtl/qlinear_engine.sv", "unexpected qlinear backend")

    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == in_dim, "input vector length mismatch")
    require(len(vec["rmsnorm_expected"]) == in_dim, "RMSNorm expected length mismatch")
    require(len(vec["bridge_expected"]) == in_dim, "bridge expected length mismatch")
    require(len(vec["expected"]) == out_dim, "output expected length mismatch")
    require(len(artifact["weights"]["attn_norm_q16"]) == in_dim, "RMS weight length mismatch")
    require(len(artifact["weights"]["q_proj_q8"]) == out_dim, "q_proj row count mismatch")
    require(all(len(row) == in_dim for row in artifact["weights"]["q_proj_q8"]), "q_proj column count mismatch")
    require(all(-128 <= value <= 127 for value in vec["input"]), "input out of int8 range")
    require(all(-128 <= value <= 127 for value in vec["bridge_expected"]), "bridge out of int8 range")
    require(all(-128 <= value <= 127 for value in vec["expected"]), "expected out of int8 range")
    require(len(artifact["trace_context"]["attn_norm_checkpoint_q8_first"]) == in_dim, "trace attn_norm context length mismatch")
    require(len(artifact["trace_context"]["q_proj_checkpoint_q8_first"]) == out_dim, "trace q_proj context length mismatch")
    require(artifact["trace_context"]["q_proj_checkpoint_scale"] > 0.0, "trace q_proj scale must be positive")
    require(len(artifact["trace_context"]["q_proj_expected_delta"]) == out_dim, "trace q_proj delta length mismatch")
    require(isinstance(artifact["trace_context"]["q_proj_within_trace_tolerance"], bool), "trace tolerance flag must be bool")
    print(f"validated {out_dir / 'block_slice_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
