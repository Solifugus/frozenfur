#!/usr/bin/env python3
"""Export calibration candidates for the SmolLM2 q_proj block slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import (
    qlinear_reference,
    quantize_symmetric_2d,
    rmsnorm_reference,
    sat_signed,
)
from export_block_trace import TENSOR_NAMES, deterministic_hidden, load_tensor


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def quantize_global(rows: list[list[float]], scale_source: list[list[float]]) -> tuple[list[list[int]], float]:
    max_abs = max(abs(value) for row in scale_source for value in row)
    scale = max_abs / 127.0 if max_abs else 1.0
    quantized = []
    for row in rows:
        quantized.append([sat_signed(int(round(value / scale)), 8) for value in row])
    return quantized, scale


def candidate_stats(outputs: list[int], target: list[int], tolerance: int) -> dict:
    deltas = [out - ref for out, ref in zip(outputs, target)]
    return {
        "mean_abs_error": sum(abs(delta) for delta in deltas) / len(deltas),
        "max_abs_error": max(abs(delta) for delta in deltas),
        "within_tolerance": sum(abs(delta) <= tolerance for delta in deltas),
        "count": len(deltas),
        "outputs_first16": outputs[:16],
        "target_first16": target[:16],
        "deltas_first16": deltas[:16],
    }


def build_report(model_dir: Path, trace_dir: Path, rows: int) -> dict:
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    model = trace["model"]
    hidden = model["hidden_size"]
    tolerance = trace["tolerance_contract"]["activation_q8_abs"]
    require(rows <= hidden, "row count cannot exceed hidden size")

    attn_weights = load_tensor(model_dir, TENSOR_NAMES["attn_norm"])[:hidden]
    q_weights_full = load_tensor(model_dir, TENSOR_NAMES["q_proj"])[:, :hidden]
    q_rows = q_weights_full[:rows].tolist()
    q_target = trace["checkpoints"]["q_proj"]["quantized"]["values"][:rows]
    trace_attn_q8 = trace["checkpoints"]["attn_norm"]["quantized"]["values"][:hidden]

    hidden_input = [int(round(value * 128.0)) for value in deterministic_hidden(hidden).tolist()]
    rms_weights = [int(round(float(value) * 256.0)) for value in attn_weights.tolist()]
    raw_rms = rmsnorm_reference(hidden_input, rms_weights, 1)
    raw_bridge = [sat_signed(value, 8) for value in raw_rms]

    weight_modes = {
        "selected_rows_symmetric": quantize_symmetric_2d(q_rows),
        "full_q_proj_symmetric": quantize_global(q_rows, q_weights_full.tolist()),
    }
    activation_modes = {
        "raw_rms_saturating_cast": raw_bridge,
        "trace_attn_norm_q8": trace_attn_q8,
    }

    candidates = []
    for weight_mode, (weights, weight_scale) in weight_modes.items():
        for activation_mode, activations in activation_modes.items():
            for shift in range(16):
                outputs = qlinear_reference(activations, weights, shift)
                stats = candidate_stats(outputs, q_target, tolerance)
                candidates.append(
                    {
                        "weight_mode": weight_mode,
                        "activation_mode": activation_mode,
                        "shift": shift,
                        "weight_scale": weight_scale,
                        **stats,
                    }
                )

    candidates.sort(key=lambda item: (item["mean_abs_error"], item["max_abs_error"], -item["within_tolerance"]))
    best = candidates[0]
    return {
        "calibration_version": 1,
        "name": "smollm2.block0.q_proj.calibration",
        "source_trace": str(trace_dir / "block_trace.json"),
        "model_dir": str(model_dir),
        "rows": rows,
        "hidden_size": hidden,
        "tolerance": {
            "q8_abs": tolerance,
            "source": "block_trace.json:tolerance_contract.activation_q8_abs",
        },
        "current_full_row": {
            "activation_mode": "raw_rms_saturating_cast",
            "weight_mode": "selected_rows_symmetric",
            "shift": 10,
            "output_first": -20,
            "target_first": q_target[0],
            "delta_first": -20 - q_target[0],
        },
        "best": best,
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_calibration"))
    parser.add_argument("--rows", type=int, default=64)
    args = parser.parse_args()

    report = build_report(args.model_dir, args.trace_dir, args.rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "block_calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    best = report["best"]
    print(f"wrote {args.out_dir}")
    print(f"rows={report['rows']}")
    print(
        "best="
        f"{best['activation_mode']} {best['weight_mode']} shift={best['shift']} "
        f"mae={best['mean_abs_error']:.4g} max={best['max_abs_error']} "
        f"within={best['within_tolerance']}/{best['count']}"
    )


if __name__ == "__main__":
    main()
