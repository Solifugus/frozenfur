#!/usr/bin/env python3
"""Export a two-block graph partition example from the tiny composed graph."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path


def write_partition_example(source_dir: Path, out_dir: Path) -> None:
    graph = json.loads((source_dir / "graph_ir.json").read_text())
    partitioned = copy.deepcopy(graph)
    partitioned["name"] = "smollm2.slice.rmsnorm_qlinear.two_block_graph"
    partitioned["device_topology"] = {
        "version": 1,
        "devices": [
            {
                "id": "chip0",
                "kind": "logical_fpga",
                "role": "producer_block",
            },
            {
                "id": "chip1",
                "kind": "logical_fpga",
                "role": "consumer_block",
            },
        ],
        "links": [
            {
                "id": "link0",
                "kind": "logical_hidden_state_link",
                "from": "chip0",
                "to": "chip1",
                "transport": "hidden_state_packet",
            }
        ],
    }
    partitioned["placement"] = {
        "strategy": "two_block_layer_pipeline",
        "default_device": "chip0",
        "partition_kind": "layer_block",
    }
    partitioned["partitioning"] = {
        "version": 1,
        "strategy": "two_block_layer_pipeline",
        "default_block_kind": "layer_block",
        "degenerate_single_device": False,
        "blocks": [
            {
                "id": "block0",
                "kind": "layer_block",
                "device": "chip0",
                "node_ids": ["rms0", "bridge0"],
                "layer_range": {
                    "start": 0,
                    "end": 0,
                    "inclusive": True,
                },
                "input_edges": ["e_hidden_in_rms0"],
                "output_edges": ["e_bridge0_linear0"],
            },
            {
                "id": "block1",
                "kind": "layer_block",
                "device": "chip1",
                "node_ids": ["linear0"],
                "layer_range": {
                    "start": 1,
                    "end": 1,
                    "inclusive": True,
                },
                "input_edges": ["e_bridge0_linear0"],
                "output_edges": ["e_linear0_out"],
            },
        ],
        "inter_block_edges": ["e_bridge0_linear0"],
        "chip_boundary_policy": {
            "default_edge_transport": "local",
            "packetized_edge_transport": "hidden_state_packet",
            "adapter_location": "producer_block",
        },
    }

    for node in partitioned["nodes"]:
        if node["id"] in {"rms0", "bridge0"}:
            node["placement"]["device"] = "chip0"
            node["placement"]["block"] = "block0"
            node["placement"]["partition_kind"] = "layer_block"
        else:
            node["placement"]["device"] = "chip1"
            node["placement"]["block"] = "block1"
            node["placement"]["partition_kind"] = "layer_block"

    for edge in partitioned["edges"]:
        if edge["id"] == "e_bridge0_linear0":
            edge["transport"] = {
                "kind": "hidden_state_packet",
                "source_device": "chip0",
                "dest_device": "chip1",
                "link": "link0",
                "packet_format": {
                    "format": "signed_int",
                    "bits": edge["numeric"]["bits"],
                    "dim": edge["shape"]["dim"],
                },
            }
        elif edge["id"] == "e_linear0_out":
            edge["transport"] = {
                "kind": "local",
                "source_device": "chip1",
                "dest_device": "chip1",
                "packet_format": None,
            }
        else:
            edge["transport"] = {
                "kind": "local",
                "source_device": "chip0",
                "dest_device": "chip0",
                "packet_format": None,
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_dir / "composed_artifact.json", out_dir / "composed_artifact.json")
    (out_dir / "graph_ir.json").write_text(json.dumps(partitioned, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path("generated/smollm2_composed"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_partitioned_graph"))
    args = parser.parse_args()

    write_partition_example(args.source_dir, args.out_dir)
    print(f"wrote {args.out_dir}")
    print("strategy=two_block_layer_pipeline")
    print("packet_edge=e_bridge0_linear0")


if __name__ == "__main__":
    main()
