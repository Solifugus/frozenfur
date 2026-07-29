#!/usr/bin/env python3
"""Validate the planned SmolLM2 transformer-block graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED_NODES = [
    "attn_norm",
    "q_proj",
    "k_proj",
    "v_proj",
    "rope",
    "kv_cache",
    "attention",
    "o_proj",
    "attn_residual",
    "mlp_norm",
    "gate_proj",
    "up_proj",
    "swiglu",
    "down_proj",
    "mlp_residual",
]

REQUIRED_PACKET_EDGES = [
    "e_attn_residual_mlp_norm",
    "e_attn_residual_mlp_residual",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def endpoint_owner(endpoint: str) -> str:
    return endpoint.split(".", 1)[0]


def validate(out_dir: Path) -> None:
    plan = json.loads((out_dir / "block_graph_plan.json").read_text())
    require(plan["ir_version"] == 1, "unsupported block plan version")
    require(plan["op"] == "transformer_block_plan", "unexpected plan op")
    model = plan["model"]
    require(model["architecture"] == "llama_decoder_block", "unexpected architecture")
    require(model["hidden_size"] == 576, "unexpected hidden size")
    require(model["intermediate_size"] == 1536, "unexpected intermediate size")
    require(model["num_attention_heads"] == 9, "unexpected attention head count")
    require(model["num_key_value_heads"] == 3, "unexpected KV head count")
    require(model["head_dim"] == 64, "unexpected head dimension")

    topology = plan["device_topology"]
    device_ids = {device["id"] for device in topology["devices"]}
    require(device_ids == {"chip0", "chip1"}, "block plan must define chip0 and chip1")
    require(len(topology["links"]) == 1, "block plan must define one hidden-state link")

    nodes = {node["id"]: node for node in plan["nodes"]}
    require(list(nodes) == REQUIRED_NODES, "unexpected block node order")
    require(nodes["q_proj"]["shape"] == {"in_dim": 576, "out_dim": 576}, "bad q_proj shape")
    require(nodes["k_proj"]["shape"] == {"in_dim": 576, "out_dim": 192}, "bad k_proj shape")
    require(nodes["v_proj"]["shape"] == {"in_dim": 576, "out_dim": 192}, "bad v_proj shape")
    require(nodes["gate_proj"]["shape"] == {"in_dim": 576, "out_dim": 1536}, "bad gate_proj shape")
    require(nodes["up_proj"]["shape"] == {"in_dim": 576, "out_dim": 1536}, "bad up_proj shape")
    require(nodes["down_proj"]["shape"] == {"in_dim": 1536, "out_dim": 576}, "bad down_proj shape")

    partitioning = plan["partitioning"]
    require(partitioning["strategy"] == "two_block_layer_pipeline", "unexpected partition strategy")
    require(partitioning["inter_block_edges"] == REQUIRED_PACKET_EDGES, "unexpected inter-block edges")
    blocks = {block["id"]: block for block in partitioning["blocks"]}
    require(list(blocks) == ["block0_attention", "block1_mlp"], "unexpected blocks")
    require(blocks["block0_attention"]["device"] == "chip0", "attention block must be on chip0")
    require(blocks["block1_mlp"]["device"] == "chip1", "MLP block must be on chip1")

    for node in nodes.values():
        placement = node["placement"]
        require(placement["device"] in device_ids, f"{node['id']} has unknown device")
        require(placement["block"] in blocks, f"{node['id']} has unknown block")
        require(placement["partition_kind"] == "layer_block", f"{node['id']} must use layer_block placement")
        if placement["block"] == "block0_attention":
            require(placement["device"] == "chip0", f"{node['id']} block/device mismatch")
        if placement["block"] == "block1_mlp":
            require(placement["device"] == "chip1", f"{node['id']} block/device mismatch")

    edges = {edge["id"]: edge for edge in plan["edges"]}
    valid_graph_endpoints = {"graph.hidden_in", "graph.hidden_out"}
    for edge in edges.values():
        for endpoint_key in ("from", "to"):
            endpoint = edge[endpoint_key]
            owner = endpoint_owner(endpoint)
            require(owner in nodes or endpoint in valid_graph_endpoints, f"unknown endpoint: {endpoint}")
        transport = edge["transport"]
        require(transport["kind"] in {"local", "hidden_state_packet"}, "unsupported transport kind")
        require(transport["source_device"] in device_ids, "unknown source device")
        require(transport["dest_device"] in device_ids, "unknown dest device")
        if transport["kind"] == "hidden_state_packet":
            require(edge["id"] in REQUIRED_PACKET_EDGES, "only residual handoff edges may be packetized initially")
            require(transport["source_device"] == "chip0", "packet source must be chip0")
            require(transport["dest_device"] == "chip1", "packet destination must be chip1")
            require(transport["packet_format"]["bits"] == edge["numeric"]["bits"], "packet bit width mismatch")
            require(transport["packet_format"]["dim"] == edge["shape"]["dim"], "packet dim mismatch")
        else:
            require(transport["source_device"] == transport["dest_device"], "local edge cannot cross devices")

    checkpoints = plan["verification"]["required_checkpoints"]
    require(checkpoints[0] == "attn_norm", "first checkpoint should be attn_norm")
    require(checkpoints[-1] == "hidden_out", "last checkpoint should be hidden_out")
    print(f"validated {out_dir / 'block_graph_plan.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
