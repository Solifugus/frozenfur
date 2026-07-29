#!/usr/bin/env python3
"""Validate the canonical graph IR skeleton for generated compositions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def endpoint_owner(endpoint: str) -> str:
    return endpoint.split(".", 1)[0]


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "composed_artifact.json").read_text())
    ir = json.loads((out_dir / "graph_ir.json").read_text())

    require(ir["ir_version"] == 1, "unsupported graph IR version")
    require(ir["op"] == "graph", "IR op must be graph")
    require(ir["graph"]["inputs"][0]["id"] == "hidden_in", "unexpected graph input")
    require(ir["graph"]["outputs"][0]["id"] == "linear_out", "unexpected graph output")

    topology = ir["device_topology"]
    require(topology["version"] == 1, "unsupported topology version")
    require(len(topology["devices"]) >= 1, "device topology must have at least one device")
    device_ids = {device["id"] for device in topology["devices"]}
    require(ir["placement"]["default_device"] in device_ids, "default placement device missing from topology")
    partitioning = ir["partitioning"]
    require(partitioning["version"] == 1, "unsupported partitioning version")
    require(partitioning["strategy"] == "single_device_full_graph", "unexpected partitioning strategy")
    require(partitioning["degenerate_single_device"] is True, "first graph must preserve one-chip degenerate case")
    require(partitioning["chip_boundary_policy"]["adapter_location"] in {"producer_block", "consumer_block", "link_endpoint"}, "unsupported adapter location")
    blocks = {block["id"]: block for block in partitioning["blocks"]}
    require(list(blocks) == ["block0"], "unexpected block list")
    require(blocks["block0"]["device"] in device_ids, "block device missing from topology")

    nodes = {node["id"]: node for node in ir["nodes"]}
    require(list(nodes) == ["rms0", "bridge0", "linear0"], "unexpected graph node order")
    require(nodes["rms0"]["op"] == "rmsnorm", "rms0 must be RMSNorm")
    require(nodes["rms0"]["schedule"]["kind"] == "serial", "rms0 must use serial schedule")
    require(nodes["bridge0"]["op"] == "adapter", "bridge0 must be adapter")
    require(nodes["bridge0"]["adapter"]["kind"] == "signed_saturating_cast", "unexpected bridge adapter")
    require(nodes["linear0"]["op"] == "linear", "linear0 must be linear")
    require(nodes["linear0"]["schedule"]["kind"] == "single_mac_serial", "unexpected qlinear schedule")

    for node in nodes.values():
        placement = node["placement"]
        require(placement["device"] in device_ids, f"{node['id']} placement device missing from topology")
        require(placement["block"] in blocks, f"{node['id']} placement block missing from partitioning")
        require(placement["partition_kind"] in {"full_op", "layer_block", "tensor_shard"}, "unsupported node partition kind")
        require(placement["shard"]["count"] >= 1, "invalid shard count")
        require(0 <= placement["shard"]["index"] < placement["shard"]["count"], "invalid shard index")

    edge_ids = [edge["id"] for edge in ir["edges"]]
    require(
        edge_ids == ["e_hidden_in_rms0", "e_rms0_bridge0", "e_bridge0_linear0", "e_linear0_out"],
        "unexpected graph edge order",
    )
    valid_graph_endpoints = {"graph.hidden_in", "graph.linear_out"}
    for edge in ir["edges"]:
        for endpoint_key in ("from", "to"):
            endpoint = edge[endpoint_key]
            owner = endpoint_owner(endpoint)
            require(owner in nodes or endpoint in valid_graph_endpoints, f"unknown edge endpoint: {endpoint}")
        transport = edge["transport"]
        require(transport["kind"] in {"local", "hidden_state_packet"}, "unsupported edge transport")
        require(transport["source_device"] in device_ids, "edge source device missing from topology")
        require(transport["dest_device"] in device_ids, "edge destination device missing from topology")
        if transport["kind"] == "local":
            require(transport["source_device"] == transport["dest_device"], "local edge cannot cross devices")
            require(transport["packet_format"] is None, "local edge must not define packet format")

    block0 = blocks["block0"]
    require(block0["node_ids"] == ["rms0", "bridge0", "linear0"], "unexpected block nodes")
    require(block0["input_edges"] == ["e_hidden_in_rms0"], "unexpected block input edges")
    require(block0["output_edges"] == ["e_linear0_out"], "unexpected block output edges")
    require(partitioning["inter_block_edges"] == [], "one-chip graph must not have inter-block edges")

    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == ir["graph"]["inputs"][0]["shape"]["dim"], "input vector width mismatch")
    require(len(vec["expected"]) == ir["graph"]["outputs"][0]["shape"]["dim"], "output vector width mismatch")
    require(
        nodes["bridge0"]["adapter"]["from_bits"] == artifact["bridge"]["from_bits"],
        "bridge input bits mismatch",
    )
    require(
        nodes["bridge0"]["adapter"]["to_bits"] == artifact["bridge"]["to_bits"],
        "bridge output bits mismatch",
    )
    require(len(artifact["test_vectors"]) == ir["verification"]["test_vector_count"], "test vector count mismatch")
    print(f"validated {out_dir / 'graph_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
