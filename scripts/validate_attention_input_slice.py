#!/usr/bin/env python3
"""Validate generated attention-input slice artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "attention_input_slice_artifact.json").read_text())
    ir = json.loads((out_dir / "attention_input_slice_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported attention-input IR version")
    require(ir["op"] == "attention_input_slice", "unexpected attention-input op")
    require(
        artifact["nodes"] == ["attn_norm", "q_proj", "k_proj", "v_proj", "rope", "kv_cache", "attention"],
        "unexpected attention-input nodes",
    )
    require(ir["source"]["nodes"] == artifact["nodes"], "source node mismatch")
    require(artifact["contracts"]["rope"] == "identity_at_position_0", "unexpected RoPE contract")
    require(artifact["contracts"]["kv_cache"]["kind"] == "single_token_write", "unexpected KV-cache contract")
    require(artifact["contracts"]["attention"]["kind"] == "single_token_grouped_attention_value_repeat", "unexpected attention contract")

    rows = artifact["slice"]["rows_per_projection"]
    attention_rows = artifact["slice"]["attention_rows"]
    in_dim = artifact["slice"]["in_dim"]
    output_dim = artifact["slice"]["output_dim"]
    require(rows > 0, "rows per projection must be positive")
    require(attention_rows > 0, "attention rows must be positive")
    require(attention_rows % rows == 0, "attention rows must be a multiple of rows per projection")
    require(output_dim == rows * 3 + attention_rows, "attention-input output dim mismatch")
    require(ir["shape"]["input_dim"] == in_dim, "input dim mismatch")
    require(ir["shape"]["rows_per_projection"] == rows, "row count mismatch")
    require(ir["shape"]["attention_rows"] == attention_rows, "attention row count mismatch")
    require(ir["shape"]["output_dim"] == output_dim, "output dim mismatch")

    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == in_dim, "input vector length mismatch")
    require(len(vec["q_rope_expected"]) == rows, "q_rope length mismatch")
    require(len(vec["k_cache_expected"]) == rows, "k_cache length mismatch")
    require(len(vec["v_cache_expected"]) == rows, "v_cache length mismatch")
    require(len(vec["attention_expected"]) == attention_rows, "attention length mismatch")
    require(len(vec["expected"]) == output_dim, "combined expected length mismatch")
    require(
        vec["expected"]
        == vec["q_rope_expected"] + vec["k_cache_expected"] + vec["v_cache_expected"] + vec["attention_expected"],
        "combined expected ordering mismatch",
    )
    expected_attention = [vec["v_cache_expected"][idx % rows] for idx in range(attention_rows)]
    require(vec["attention_expected"] == expected_attention, "single-token attention should repeat v_cache")
    print(f"validated {out_dir / 'attention_input_slice_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
