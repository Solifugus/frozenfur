#!/usr/bin/env python3
"""Validate generated QKV slice artifact structure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "qkv_slice_artifact.json").read_text())
    ir = json.loads((out_dir / "qkv_slice_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported QKV IR version")
    require(ir["op"] == "qkv_slice", "unexpected QKV op")
    require(artifact["nodes"] == ["attn_norm", "q_proj", "k_proj", "v_proj"], "unexpected QKV nodes")
    require(ir["source"]["nodes"] == artifact["nodes"], "source node mismatch")
    row_counts = artifact["slice"].get("projection_rows")
    if row_counts is None:
        rows = artifact["slice"]["rows_per_projection"]
        row_counts = {"q_proj": rows, "k_proj": rows, "v_proj": rows}
    in_dim = artifact["slice"]["in_dim"]
    output_dim = artifact["slice"]["output_dim"]
    require(set(row_counts) == {"q_proj", "k_proj", "v_proj"}, "unexpected projection row keys")
    require(all(rows > 0 for rows in row_counts.values()), "projection rows must be positive")
    require(output_dim == sum(row_counts.values()), "QKV output dim mismatch")
    require(ir["shape"]["input_dim"] == in_dim, "input dim mismatch")
    require(ir["shape"].get("projection_rows") == row_counts, "projection row count mismatch")
    require(ir["shape"]["output_dim"] == output_dim, "output dim mismatch")
    require(ir["backend"]["rms_engine"] == "rtl/rmsnorm_serial_engine.sv", "unexpected RMS backend")
    require(ir["backend"]["qlinear_engine"] == "rtl/qlinear_sync_engine.sv", "unexpected qlinear backend")
    require(ir["backend"]["qlinear_weight_storage"] == "readmemh_sync", "unexpected weight storage")

    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == in_dim, "input vector length mismatch")
    require(len(vec["rmsnorm_expected"]) == in_dim, "RMSNorm expected length mismatch")
    require(len(vec["bridge_expected"]) == in_dim, "bridge expected length mismatch")
    require(len(vec["q_expected"]) == row_counts["q_proj"], "q expected length mismatch")
    require(len(vec["k_expected"]) == row_counts["k_proj"], "k expected length mismatch")
    require(len(vec["v_expected"]) == row_counts["v_proj"], "v expected length mismatch")
    require(len(vec["expected"]) == output_dim, "combined expected length mismatch")
    require(vec["expected"] == vec["q_expected"] + vec["k_expected"] + vec["v_expected"], "combined expected ordering mismatch")
    require(len(artifact["weights"]["attn_norm_q16"]) == in_dim, "RMS weight length mismatch")
    for projection in ["q_proj", "k_proj", "v_proj"]:
        weights = artifact["weights"][projection]
        require(len(weights) == row_counts[projection], f"{projection} row count mismatch")
        require(all(len(row) == in_dim for row in weights), f"{projection} column count mismatch")
        require(projection in artifact["numeric"]["projections"], f"{projection} numeric settings missing")
        mem_path = artifact["numeric"]["projections"][projection]["weight_mem_path"]
        require(Path(mem_path).exists(), f"{projection} weight memory file missing: {mem_path}")
    print(f"validated {out_dir / 'qkv_slice_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
