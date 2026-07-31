#!/usr/bin/env python3
"""Export calibration diagnostics for generated attention output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def stats(outputs: list[int], target: list[int], tolerance: int) -> dict:
    deltas = [out - ref for out, ref in zip(outputs, target)]
    abs_deltas = [abs(delta) for delta in deltas]
    return {
        "mean_abs_error": sum(abs_deltas) / len(abs_deltas),
        "max_abs_error": max(abs_deltas),
        "within_tolerance": sum(delta <= tolerance for delta in abs_deltas),
        "count": len(outputs),
        "outputs_first16": outputs[:16],
        "target_first16": target[:16],
        "deltas_first16": deltas[:16],
    }


def fixed_point_candidates(values: list[int], target: list[int], tolerance: int) -> list[dict]:
    candidates = []
    for shift in range(16):
        for multiplier in range(1, 2048):
            outputs = [requantize_signed(value, multiplier, shift, 8) for value in values]
            candidates.append(
                {
                    "requantizer": "fixed_point_mul_shift",
                    "multiplier": multiplier,
                    "shift": shift,
                    **stats(outputs, target, tolerance),
                }
            )
    candidates.sort(key=lambda item: (item["mean_abs_error"], item["max_abs_error"], -item["within_tolerance"], item["shift"], item["multiplier"]))
    return candidates


def head_stats(values: list[int], target: list[int], head_dim: int, tolerance: int) -> list[dict]:
    result = []
    for start in range(0, len(values), head_dim):
        head_idx = start // head_dim
        result.append(
            {
                "head": head_idx,
                **stats(values[start : start + head_dim], target[start : start + head_dim], tolerance),
            }
        )
    return result


def build_report(attention_dir: Path) -> dict:
    artifact = json.loads((attention_dir / "attention_input_slice_artifact.json").read_text())
    vec = artifact["test_vectors"][0]
    trace_context = artifact["trace_context"]
    attention = vec["attention_expected"]
    target = trace_context["attention_checkpoint_q8_first"]
    head_dim = artifact["slice"]["head_dim"]
    attention_heads = artifact["slice"]["attention_heads"]
    kv_heads = artifact["slice"]["kv_heads"]
    require(len(attention) == len(target), "attention/target length mismatch")
    require(len(attention) == head_dim * attention_heads, "attention output should cover full hidden size")
    require(attention_heads % kv_heads == 0, "attention heads must divide KV heads")

    tolerance = 2
    candidates = fixed_point_candidates(attention, target, tolerance)
    best = candidates[0]
    heads_per_kv = attention_heads // kv_heads
    per_head = head_stats(attention, target, head_dim, tolerance)
    per_kv_head = []
    for kv_head in range(kv_heads):
        start_head = kv_head * heads_per_kv
        start = start_head * head_dim
        end = start + heads_per_kv * head_dim
        per_kv_head.append(
            {
                "kv_head": kv_head,
                "output_heads": list(range(start_head, start_head + heads_per_kv)),
                **stats(attention[start:end], target[start:end], tolerance),
            }
        )

    return {
        "calibration_version": 1,
        "name": "smollm2.block0.attention.calibration",
        "source_attention": str(attention_dir / "attention_input_slice_ir.json"),
        "shape": {
            "head_dim": head_dim,
            "attention_heads": attention_heads,
            "kv_heads": kv_heads,
            "attention_rows": len(attention),
        },
        "tolerance": {
            "q8_abs": tolerance,
            "source": "block_trace.json:tolerance_contract.activation_q8_abs",
        },
        "current": {
            **stats(attention, target, tolerance),
            "trace_scale": trace_context["attention_checkpoint_scale"],
        },
        "best_output_requantizer": best,
        "per_output_head": per_head,
        "per_kv_head": per_kv_head,
        "candidates_preview": candidates[:16],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention-dir", type=Path, default=Path("generated/smollm2_block_attention_kvfull"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_attention_calibration"))
    args = parser.parse_args()

    report = build_report(args.attention_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "attention_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    best = report["best_output_requantizer"]
    current = report["current"]
    print(f"wrote {args.out_dir}")
    print(
        "current="
        f"mae={current['mean_abs_error']:.6g} max={current['max_abs_error']} "
        f"within={current['within_tolerance']}/{current['count']}"
    )
    print(
        "best_output_requantizer="
        f"mul={best['multiplier']} shift={best['shift']} "
        f"mae={best['mean_abs_error']:.6g} max={best['max_abs_error']} "
        f"within={best['within_tolerance']}/{best['count']}"
    )


if __name__ == "__main__":
    main()
