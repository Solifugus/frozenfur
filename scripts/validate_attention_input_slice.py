#!/usr/bin/env python3
"""Validate generated attention-input slice artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed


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
    attention_requantizer = artifact["contracts"]["attention"]["output_requantizer"]
    require(attention_requantizer["kind"] == "fixed_point_mul_shift_saturating_cast", "unexpected attention requantizer")
    require(attention_requantizer["multiplier"] > 0, "bad attention requantizer multiplier")
    require(attention_requantizer["shift"] >= 0, "bad attention requantizer shift")

    row_counts = artifact["slice"].get("projection_rows")
    if row_counts is None:
        rows = artifact["slice"]["rows_per_projection"]
        row_counts = {"q_proj": rows, "k_proj": rows, "v_proj": rows}
    q_rows = row_counts["q_proj"]
    k_rows = row_counts["k_proj"]
    v_rows = row_counts["v_proj"]
    head_dim = artifact["slice"]["head_dim"]
    attention_heads = artifact["slice"]["attention_heads"]
    kv_heads = artifact["slice"]["kv_heads"]
    attention_rows = artifact["slice"]["attention_rows"]
    in_dim = artifact["slice"]["in_dim"]
    output_dim = artifact["slice"]["output_dim"]
    require(q_rows > 0 and k_rows > 0 and v_rows > 0, "projection rows must be positive")
    require(k_rows == v_rows, "k/v row count mismatch")
    require(q_rows % head_dim == 0, "q rows must be a multiple of head_dim")
    require(v_rows % head_dim == 0, "v rows must be a multiple of head_dim")
    require(kv_heads == v_rows // head_dim, "KV head count mismatch")
    require(attention_heads % kv_heads == 0, "attention heads must divide KV heads")
    require(attention_rows > 0, "attention rows must be positive")
    require(attention_rows % head_dim == 0, "attention rows must be a multiple of head_dim")
    require(output_dim == q_rows + k_rows + v_rows + attention_rows, "attention-input output dim mismatch")
    require(ir["shape"]["input_dim"] == in_dim, "input dim mismatch")
    require(ir["shape"]["projection_rows"] == row_counts, "projection row count mismatch")
    require(ir["shape"]["head_dim"] == head_dim, "head dim mismatch")
    require(ir["shape"]["attention_heads"] == attention_heads, "attention head count mismatch")
    require(ir["shape"]["kv_heads"] == kv_heads, "KV head count mismatch")
    require(ir["shape"]["attention_rows"] == attention_rows, "attention row count mismatch")
    require(ir["shape"]["output_dim"] == output_dim, "output dim mismatch")

    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == in_dim, "input vector length mismatch")
    require(len(vec["q_rope_expected"]) == q_rows, "q_rope length mismatch")
    require(len(vec["k_cache_expected"]) == k_rows, "k_cache length mismatch")
    require(len(vec["v_cache_expected"]) == v_rows, "v_cache length mismatch")
    require(len(vec["attention_expected"]) == attention_rows, "attention length mismatch")
    require(len(vec["expected"]) == output_dim, "combined expected length mismatch")
    require(
        vec["expected"]
        == vec["q_rope_expected"] + vec["k_cache_expected"] + vec["v_cache_expected"] + vec["attention_expected"],
        "combined expected ordering mismatch",
    )
    heads_per_kv = attention_heads // kv_heads
    expected_attention = []
    for idx in range(attention_rows):
        head_idx = idx // head_dim
        dim_idx = idx % head_dim
        kv_head_idx = head_idx // heads_per_kv
        raw_value = vec["v_cache_expected"][kv_head_idx * head_dim + dim_idx]
        expected_attention.append(
            requantize_signed(raw_value, attention_requantizer["multiplier"], attention_requantizer["shift"], 8)
        )
    require(vec["attention_expected"] == expected_attention, "single-token attention should repeat requantized v_cache")
    trace_context = artifact["trace_context"]
    require(len(trace_context["attention_checkpoint_q8_first"]) == attention_rows, "attention trace length mismatch")
    require(len(trace_context["attention_expected_delta"]) == attention_rows, "attention delta length mismatch")
    require(trace_context["attention_checkpoint_scale"] > 0.0, "attention trace scale must be positive")
    require(trace_context["attention_max_abs_delta"] >= 0, "attention max abs delta must be non-negative")
    require(trace_context["attention_mean_abs_delta"] >= 0.0, "attention mean abs delta must be non-negative")
    require(0 <= trace_context["attention_within_abs2"] <= attention_rows, "attention abs2 count out of range")
    require(0 <= trace_context["attention_within_abs4"] <= attention_rows, "attention abs4 count out of range")
    print(f"validated {out_dir / 'attention_input_slice_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
