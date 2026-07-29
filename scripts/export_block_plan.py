#!/usr/bin/env python3
"""Export the first transformer-block graph plan without generating block RTL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def local_transport(device: str = "chip0") -> dict:
    return {
        "kind": "local",
        "source_device": device,
        "dest_device": device,
        "packet_format": None,
    }


def packet_transport(source: str, dest: str, bits: int, dim: int) -> dict:
    return {
        "kind": "hidden_state_packet",
        "source_device": source,
        "dest_device": dest,
        "link": f"{source}_{dest}_hidden",
        "packet_format": {
            "format": "signed_int",
            "bits": bits,
            "dim": dim,
        },
    }


def node(node_id: str, op: str, shape: dict, numeric: dict, schedule: dict, block: str, device: str) -> dict:
    return {
        "id": node_id,
        "op": op,
        "shape": shape,
        "numeric": numeric,
        "schedule": schedule,
        "backend": {
            "kind": "planned",
            "status": "not_generated",
        },
        "placement": {
            "device": device,
            "block": block,
            "partition_kind": "layer_block",
            "shard": {
                "kind": "none",
                "index": 0,
                "count": 1,
            },
        },
    }


def edge(edge_id: str, source: str, dest: str, dim: int, bits: int, transport: dict) -> dict:
    return {
        "id": edge_id,
        "from": source,
        "to": dest,
        "shape": {"dim": dim},
        "numeric": {
            "dtype": "int",
            "signed": True,
            "bits": bits,
        },
        "stream": edge_id,
        "transport": transport,
    }


def build_plan(config: dict, out_dir: Path) -> dict:
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = hidden // heads
    kv_dim = kv_heads * head_dim
    activation_bits = 8

    hidden_q8 = {"dtype": "int", "signed": True, "bits": activation_bits}
    acc = {"dtype": "int", "signed": True, "bits": 32}
    weight_q8 = {"dtype": "int", "signed": True, "bits": 8}
    serial_linear = {"kind": "single_mac_serial", "loop_order": ["out_dim", "in_dim"]}
    serial_rms = {"kind": "serial", "reduction": "serial", "output": "serial", "handshake": "start_busy_done"}

    nodes = [
        node("attn_norm", "rmsnorm", {"dim": hidden}, {"input": hidden_q8, "output": hidden_q8}, serial_rms, "block0_attention", "chip0"),
        node("q_proj", "linear", {"in_dim": hidden, "out_dim": hidden}, {"input": hidden_q8, "weight": weight_q8, "accumulator": acc, "output": hidden_q8}, serial_linear, "block0_attention", "chip0"),
        node("k_proj", "linear", {"in_dim": hidden, "out_dim": kv_dim}, {"input": hidden_q8, "weight": weight_q8, "accumulator": acc, "output": hidden_q8}, serial_linear, "block0_attention", "chip0"),
        node("v_proj", "linear", {"in_dim": hidden, "out_dim": kv_dim}, {"input": hidden_q8, "weight": weight_q8, "accumulator": acc, "output": hidden_q8}, serial_linear, "block0_attention", "chip0"),
        node("rope", "rope", {"q_dim": hidden, "k_dim": kv_dim, "head_dim": head_dim}, {"input": hidden_q8, "output": hidden_q8}, {"kind": "planned_lookup_rotate"}, "block0_attention", "chip0"),
        node("kv_cache", "kv_cache_update", {"k_dim": kv_dim, "v_dim": kv_dim}, {"input": hidden_q8, "output": hidden_q8}, {"kind": "external_memory_update"}, "block0_attention", "chip0"),
        node("attention", "grouped_attention", {"q_dim": hidden, "kv_dim": kv_dim, "heads": heads, "kv_heads": kv_heads}, {"input": hidden_q8, "accumulator": acc, "output": hidden_q8}, {"kind": "planned_streaming_attention"}, "block0_attention", "chip0"),
        node("o_proj", "linear", {"in_dim": hidden, "out_dim": hidden}, {"input": hidden_q8, "weight": weight_q8, "accumulator": acc, "output": hidden_q8}, serial_linear, "block0_attention", "chip0"),
        node("attn_residual", "residual_add", {"dim": hidden}, {"input": hidden_q8, "output": hidden_q8}, {"kind": "element_serial_saturating_add"}, "block0_attention", "chip0"),
        node("mlp_norm", "rmsnorm", {"dim": hidden}, {"input": hidden_q8, "output": hidden_q8}, serial_rms, "block1_mlp", "chip1"),
        node("gate_proj", "linear", {"in_dim": hidden, "out_dim": intermediate}, {"input": hidden_q8, "weight": weight_q8, "accumulator": acc, "output": hidden_q8}, serial_linear, "block1_mlp", "chip1"),
        node("up_proj", "linear", {"in_dim": hidden, "out_dim": intermediate}, {"input": hidden_q8, "weight": weight_q8, "accumulator": acc, "output": hidden_q8}, serial_linear, "block1_mlp", "chip1"),
        node("swiglu", "swiglu", {"dim": intermediate}, {"input": hidden_q8, "output": hidden_q8}, {"kind": "planned_lut_or_piecewise"}, "block1_mlp", "chip1"),
        node("down_proj", "linear", {"in_dim": intermediate, "out_dim": hidden}, {"input": hidden_q8, "weight": weight_q8, "accumulator": acc, "output": hidden_q8}, serial_linear, "block1_mlp", "chip1"),
        node("mlp_residual", "residual_add", {"dim": hidden}, {"input": hidden_q8, "output": hidden_q8}, {"kind": "element_serial_saturating_add"}, "block1_mlp", "chip1"),
    ]

    edges = [
        edge("e_hidden_in_attn_norm", "graph.hidden_in", "attn_norm.input_vec", hidden, activation_bits, local_transport("chip0")),
        edge("e_hidden_in_attn_residual", "graph.hidden_in", "attn_residual.residual_vec", hidden, activation_bits, local_transport("chip0")),
        edge("e_attn_norm_q", "attn_norm.output_vec", "q_proj.input_vec", hidden, activation_bits, local_transport("chip0")),
        edge("e_attn_norm_k", "attn_norm.output_vec", "k_proj.input_vec", hidden, activation_bits, local_transport("chip0")),
        edge("e_attn_norm_v", "attn_norm.output_vec", "v_proj.input_vec", hidden, activation_bits, local_transport("chip0")),
        edge("e_q_rope", "q_proj.output_vec", "rope.q_input", hidden, activation_bits, local_transport("chip0")),
        edge("e_k_rope", "k_proj.output_vec", "rope.k_input", kv_dim, activation_bits, local_transport("chip0")),
        edge("e_v_cache", "v_proj.output_vec", "kv_cache.v_input", kv_dim, activation_bits, local_transport("chip0")),
        edge("e_rope_attention", "rope.output_vec", "attention.qk_input", hidden, activation_bits, local_transport("chip0")),
        edge("e_cache_attention", "kv_cache.output_vec", "attention.v_input", kv_dim, activation_bits, local_transport("chip0")),
        edge("e_attention_o", "attention.output_vec", "o_proj.input_vec", hidden, activation_bits, local_transport("chip0")),
        edge("e_o_residual", "o_proj.output_vec", "attn_residual.input_vec", hidden, activation_bits, local_transport("chip0")),
        edge("e_attn_residual_mlp_norm", "attn_residual.output_vec", "mlp_norm.input_vec", hidden, activation_bits, packet_transport("chip0", "chip1", activation_bits, hidden)),
        edge("e_attn_residual_mlp_residual", "attn_residual.output_vec", "mlp_residual.residual_vec", hidden, activation_bits, packet_transport("chip0", "chip1", activation_bits, hidden)),
        edge("e_mlp_norm_gate", "mlp_norm.output_vec", "gate_proj.input_vec", hidden, activation_bits, local_transport("chip1")),
        edge("e_mlp_norm_up", "mlp_norm.output_vec", "up_proj.input_vec", hidden, activation_bits, local_transport("chip1")),
        edge("e_gate_swiglu", "gate_proj.output_vec", "swiglu.gate_input", intermediate, activation_bits, local_transport("chip1")),
        edge("e_up_swiglu", "up_proj.output_vec", "swiglu.up_input", intermediate, activation_bits, local_transport("chip1")),
        edge("e_swiglu_down", "swiglu.output_vec", "down_proj.input_vec", intermediate, activation_bits, local_transport("chip1")),
        edge("e_down_residual", "down_proj.output_vec", "mlp_residual.input_vec", hidden, activation_bits, local_transport("chip1")),
        edge("e_mlp_residual_out", "mlp_residual.output_vec", "graph.hidden_out", hidden, activation_bits, local_transport("chip1")),
    ]

    return {
        "ir_version": 1,
        "op": "transformer_block_plan",
        "name": "smollm2.block0.plan",
        "model": {
            "kind": "SmolLM2-135M",
            "architecture": "llama_decoder_block",
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": config["rms_norm_eps"],
        },
        "graph": {
            "inputs": [{"id": "hidden_in", "shape": {"dim": hidden}, "numeric": hidden_q8}],
            "outputs": [{"id": "hidden_out", "shape": {"dim": hidden}, "numeric": hidden_q8}],
        },
        "nodes": nodes,
        "edges": edges,
        "partitioning": {
            "version": 1,
            "strategy": "two_block_layer_pipeline",
            "default_block_kind": "layer_block",
            "degenerate_single_device": False,
            "blocks": [
                {
                    "id": "block0_attention",
                    "kind": "layer_block",
                    "device": "chip0",
                    "node_ids": [item["id"] for item in nodes if item["placement"]["block"] == "block0_attention"],
                    "packetizable_output_edges": ["e_attn_residual_mlp_norm", "e_attn_residual_mlp_residual"],
                },
                {
                    "id": "block1_mlp",
                    "kind": "layer_block",
                    "device": "chip1",
                    "node_ids": [item["id"] for item in nodes if item["placement"]["block"] == "block1_mlp"],
                    "packetizable_input_edges": ["e_attn_residual_mlp_norm", "e_attn_residual_mlp_residual"],
                },
            ],
            "inter_block_edges": ["e_attn_residual_mlp_norm", "e_attn_residual_mlp_residual"],
            "chip_boundary_policy": {
                "default_edge_transport": "local",
                "packetized_edge_transport": "hidden_state_packet",
                "adapter_location": "producer_block",
            },
        },
        "device_topology": {
            "version": 1,
            "devices": [
                {"id": "chip0", "kind": "logical_fpga", "role": "attention_block"},
                {"id": "chip1", "kind": "logical_fpga", "role": "mlp_block"},
            ],
            "links": [
                {"id": "chip0_chip1_hidden", "kind": "logical_hidden_state_link", "from": "chip0", "to": "chip1", "transport": "hidden_state_packet"}
            ],
        },
        "placement": {
            "strategy": "two_block_layer_pipeline",
            "default_device": "chip0",
            "partition_kind": "layer_block",
        },
        "backend": {
            "status": "plan_only",
            "rtl_generated": False,
        },
        "verification": {
            "status": "planned",
            "reference_trace": "future_python_block_trace",
            "required_checkpoints": [
                "attn_norm",
                "q_proj",
                "k_proj",
                "v_proj",
                "attention",
                "o_proj",
                "attn_residual",
                "mlp_norm",
                "gate_proj",
                "up_proj",
                "swiglu",
                "down_proj",
                "hidden_out",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("models/SmolLM2-135M/config.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_plan"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan = build_plan(config, args.out_dir)
    (args.out_dir / "block_graph_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"wrote {args.out_dir}")
    print(f"nodes={len(plan['nodes'])}")
    print(f"edges={len(plan['edges'])}")
    print(f"inter_block_edges={plan['partitioning']['inter_block_edges']}")


if __name__ == "__main__":
    main()
