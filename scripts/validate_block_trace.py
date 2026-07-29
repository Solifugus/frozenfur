#!/usr/bin/env python3
"""Validate the SmolLM2 transformer-block Python reference trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CHECKPOINT_DIMS = {
    "attn_norm": 576,
    "q_proj": 576,
    "k_proj": 192,
    "v_proj": 192,
    "attention": 576,
    "o_proj": 576,
    "attn_residual": 576,
    "mlp_norm": 576,
    "gate_proj": 1536,
    "up_proj": 1536,
    "swiglu": 1536,
    "down_proj": 576,
    "hidden_out": 576,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(plan_dir: Path, trace_dir: Path) -> None:
    plan = json.loads((plan_dir / "block_graph_plan.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())

    require(trace["trace_version"] == 1, "unsupported trace version")
    require(trace["model"]["hidden_size"] == plan["model"]["hidden_size"], "hidden size mismatch")
    require(trace["model"]["intermediate_size"] == plan["model"]["intermediate_size"], "intermediate size mismatch")
    require(trace["model"]["num_attention_heads"] == plan["model"]["num_attention_heads"], "attention head count mismatch")
    require(trace["model"]["num_key_value_heads"] == plan["model"]["num_key_value_heads"], "KV head count mismatch")
    require(trace["execution"]["sequence_length"] == 1, "initial trace must be single-token")
    require(trace["execution"]["token_position"] == 0, "initial trace must use token position 0")
    require(trace["execution"]["rope"] == "identity_at_position_0", "unexpected RoPE trace mode")

    required = plan["verification"]["required_checkpoints"]
    checkpoints = trace["checkpoints"]
    require(list(checkpoints) == required, "trace checkpoint order must match plan")
    require(set(checkpoints) == set(CHECKPOINT_DIMS), "unexpected checkpoint names")

    for name in required:
        item = checkpoints[name]
        expected_dim = CHECKPOINT_DIMS[name]
        require(item["shape"]["dim"] == expected_dim, f"bad shape for {name}")
        quant = item["quantized"]
        require(quant["dtype"] == "int", f"{name} must be integer quantized")
        require(quant["signed"] is True, f"{name} must be signed")
        require(quant["bits"] == 8, f"{name} must be q8")
        require(quant["scale"] > 0.0, f"{name} scale must be positive")
        require(len(quant["values"]) == expected_dim, f"{name} q8 vector length mismatch")
        require(quant["first16"] == quant["values"][:16], f"{name} first16 mismatch")
        require(all(isinstance(value, int) for value in quant["values"]), f"{name} q8 values must be ints")
        require(all(-127 <= value <= 127 for value in quant["values"]), f"{name} q8 out of range")
        require(quant["sum"] == sum(quant["values"]), f"{name} q8 sum mismatch")
        require(quant["abs_sum"] == sum(abs(value) for value in quant["values"]), f"{name} q8 abs_sum mismatch")

    tolerance = trace["tolerance_contract"]
    require(tolerance["kind"] == "checkpoint_q8", "unexpected tolerance kind")
    require(tolerance["activation_q8_abs"] >= 0, "activation tolerance must be non-negative")
    require(tolerance["final_q8_abs"] >= tolerance["activation_q8_abs"], "final tolerance should cover accumulated error")
    print(f"validated {trace_dir / 'block_trace.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-dir", type=Path, default=Path("generated/smollm2_block_plan"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    args = parser.parse_args()
    validate(args.plan_dir, args.trace_dir)


if __name__ == "__main__":
    main()
