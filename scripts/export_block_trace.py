#!/usr/bin/env python3
"""Export a Python reference trace for one planned SmolLM2 transformer block."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np


TENSOR_NAMES = {
    "attn_norm": "model.layers.0.input_layernorm.weight",
    "q_proj": "model.layers.0.self_attn.q_proj.weight",
    "k_proj": "model.layers.0.self_attn.k_proj.weight",
    "v_proj": "model.layers.0.self_attn.v_proj.weight",
    "o_proj": "model.layers.0.self_attn.o_proj.weight",
    "mlp_norm": "model.layers.0.post_attention_layernorm.weight",
    "gate_proj": "model.layers.0.mlp.gate_proj.weight",
    "up_proj": "model.layers.0.mlp.up_proj.weight",
    "down_proj": "model.layers.0.mlp.down_proj.weight",
}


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


def dtype_size(dtype: str) -> int:
    if dtype in {"BF16", "F16"}:
        return 2
    if dtype == "F32":
        return 4
    raise SystemExit(f"Unsupported safetensors dtype: {dtype}")


def tensor_file_for(model_dir: Path, tensor_name: str) -> Path:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        return model_dir / index["weight_map"][tensor_name]
    return model_dir / "model.safetensors"


def read_safetensor(tensor_path: Path, tensor_name: str) -> np.ndarray:
    with tensor_path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        require(tensor_name in header, f"Tensor not found in {tensor_path}: {tensor_name}")

        meta = header[tensor_name]
        dtype = meta["dtype"]
        shape = meta["shape"]
        elem_size = dtype_size(dtype)
        count = int(np.prod(shape))
        data_start = 8 + header_size + meta["data_offsets"][0]
        handle.seek(data_start)
        raw = handle.read(count * elem_size)

    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        data = (u16 << 16).view(np.float32)
    elif dtype == "F16":
        data = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "F32":
        data = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    else:
        raise SystemExit(f"Unsupported safetensors dtype: {dtype}")

    return np.array(data.reshape(shape), dtype=np.float32, copy=True)


def load_tensor(model_dir: Path, tensor_name: str) -> np.ndarray:
    return read_safetensor(tensor_file_for(model_dir, tensor_name), tensor_name)


def rmsnorm(values: np.ndarray, weights: np.ndarray, eps: float) -> np.ndarray:
    denom = np.sqrt(np.mean(values * values, dtype=np.float32) + np.float32(eps))
    return (values / denom) * weights


def silu(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -60.0, 60.0)
    return values / (1.0 + np.exp(-clipped, dtype=np.float32))


def deterministic_hidden(dim: int) -> np.ndarray:
    q8 = np.array([((idx * 37 + 11) % 255) - 127 for idx in range(dim)], dtype=np.float32)
    return q8 / 128.0


def quantize_q8(values: np.ndarray) -> tuple[float, list[int]]:
    max_abs = float(np.max(np.abs(values))) if values.size else 0.0
    scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    q = np.clip(np.rint(values / scale), -127, 127).astype(np.int16)
    return scale, [int(item) for item in q.tolist()]


def stats(values: np.ndarray) -> dict:
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values, dtype=np.float64)),
        "l2": float(np.sqrt(np.sum(values.astype(np.float64) * values.astype(np.float64)))),
        "first8": [float(item) for item in values[:8].tolist()],
    }


def checkpoint(values: np.ndarray) -> dict:
    scale, q8 = quantize_q8(values)
    return {
        "shape": {"dim": int(values.shape[0])},
        "float32": stats(values),
        "quantized": {
            "dtype": "int",
            "signed": True,
            "bits": 8,
            "scale": scale,
            "values": q8,
            "first16": q8[:16],
            "sum": int(sum(q8)),
            "abs_sum": int(sum(abs(item) for item in q8)),
        },
    }


def grouped_single_token_attention(v_proj: np.ndarray, hidden: int, heads: int, kv_heads: int) -> np.ndarray:
    head_dim = hidden // heads
    heads_per_kv = heads // kv_heads
    v_heads = v_proj.reshape(kv_heads, head_dim)
    out_heads = []
    for head_idx in range(heads):
        out_heads.append(v_heads[head_idx // heads_per_kv])
    return np.concatenate(out_heads).astype(np.float32)


def build_trace(model_dir: Path, plan_dir: Path) -> dict:
    plan = json.loads((plan_dir / "block_graph_plan.json").read_text())
    model = plan["model"]
    hidden = model["hidden_size"]
    intermediate = model["intermediate_size"]
    heads = model["num_attention_heads"]
    kv_heads = model["num_key_value_heads"]
    eps = model["rms_norm_eps"]

    require(heads % kv_heads == 0, "attention heads must be divisible by KV heads")
    require(hidden // heads == model["head_dim"], "plan head_dim does not match hidden/head count")

    tensors = {name: load_tensor(model_dir, tensor_name) for name, tensor_name in TENSOR_NAMES.items()}
    require(tensors["attn_norm"].shape == (hidden,), "bad input layernorm shape")
    require(tensors["mlp_norm"].shape == (hidden,), "bad post-attention layernorm shape")
    require(tensors["q_proj"].shape == (hidden, hidden), "bad q_proj shape")
    require(tensors["k_proj"].shape == (kv_heads * model["head_dim"], hidden), "bad k_proj shape")
    require(tensors["v_proj"].shape == (kv_heads * model["head_dim"], hidden), "bad v_proj shape")
    require(tensors["o_proj"].shape == (hidden, hidden), "bad o_proj shape")
    require(tensors["gate_proj"].shape == (intermediate, hidden), "bad gate_proj shape")
    require(tensors["up_proj"].shape == (intermediate, hidden), "bad up_proj shape")
    require(tensors["down_proj"].shape == (hidden, intermediate), "bad down_proj shape")

    hidden_in = deterministic_hidden(hidden)
    attn_norm = rmsnorm(hidden_in, tensors["attn_norm"], eps).astype(np.float32)
    q_proj = (tensors["q_proj"] @ attn_norm).astype(np.float32)
    k_proj = (tensors["k_proj"] @ attn_norm).astype(np.float32)
    v_proj = (tensors["v_proj"] @ attn_norm).astype(np.float32)
    attention = grouped_single_token_attention(v_proj, hidden, heads, kv_heads)
    o_proj = (tensors["o_proj"] @ attention).astype(np.float32)
    attn_residual = (hidden_in + o_proj).astype(np.float32)
    mlp_norm = rmsnorm(attn_residual, tensors["mlp_norm"], eps).astype(np.float32)
    gate_proj = (tensors["gate_proj"] @ mlp_norm).astype(np.float32)
    up_proj = (tensors["up_proj"] @ mlp_norm).astype(np.float32)
    swiglu = (silu(gate_proj) * up_proj).astype(np.float32)
    down_proj = (tensors["down_proj"] @ swiglu).astype(np.float32)
    hidden_out = (attn_residual + down_proj).astype(np.float32)

    values = {
        "attn_norm": attn_norm,
        "q_proj": q_proj,
        "k_proj": k_proj,
        "v_proj": v_proj,
        "attention": attention,
        "o_proj": o_proj,
        "attn_residual": attn_residual,
        "mlp_norm": mlp_norm,
        "gate_proj": gate_proj,
        "up_proj": up_proj,
        "swiglu": swiglu,
        "down_proj": down_proj,
        "hidden_out": hidden_out,
    }

    required = plan["verification"]["required_checkpoints"]
    require(list(values) == required, "trace checkpoint order must match block plan")
    for name, dim in CHECKPOINT_DIMS.items():
        require(values[name].shape == (dim,), f"bad checkpoint shape for {name}")

    return {
        "trace_version": 1,
        "name": "smollm2.block0.python_reference_trace",
        "source_plan": str(plan_dir / "block_graph_plan.json"),
        "model": {
            "model_dir": str(model_dir),
            "architecture": model["architecture"],
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": model["head_dim"],
            "rms_norm_eps": eps,
        },
        "execution": {
            "layer_index": 0,
            "token_position": 0,
            "sequence_length": 1,
            "rope": "identity_at_position_0",
            "attention": "single_token_grouped_attention",
            "input": {
                "kind": "deterministic_q8_dequant",
                "scale": 1.0 / 128.0,
                "q8_first16": [int(round(item * 128.0)) for item in hidden_in[:16].tolist()],
            },
        },
        "tensor_names": TENSOR_NAMES,
        "tolerance_contract": {
            "kind": "checkpoint_q8",
            "activation_q8_abs": 2,
            "final_q8_abs": 4,
            "float32": "diagnostic_reference_only",
        },
        "checkpoints": {name: checkpoint(values[name]) for name in required},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--plan-dir", type=Path, default=Path("generated/smollm2_block_plan"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trace = build_trace(args.model_dir, args.plan_dir)
    (args.out_dir / "block_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(f"wrote {args.out_dir}")
    print(f"checkpoints={len(trace['checkpoints'])}")
    print(f"hidden_out_scale={trace['checkpoints']['hidden_out']['quantized']['scale']:.8g}")


if __name__ == "__main__":
    main()
