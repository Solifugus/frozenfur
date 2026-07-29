#!/usr/bin/env python3
"""Validate generated composed IR against its artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "composed_artifact.json").read_text())
    ir = json.loads((out_dir / "composed_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported composed IR version")
    require(ir["op"] == "composition", "IR op must be composition")
    require([op["op"] for op in ir["ops"]] == ["rmsnorm", "linear"], "unexpected op sequence")
    require(ir["ops"][0]["schedule"]["kind"] == "serial", "first composed trace expects serial RMSNorm")
    require(ir["ops"][1]["schedule"]["kind"] == "single_mac_serial", "unexpected qlinear schedule")
    require(len(ir["edges"]) == 1, "expected one composition edge")
    edge = ir["edges"][0]
    require(edge["from"] == "rms0.output_vec", "unexpected source edge")
    require(edge["to"] == "linear0.input_vec", "unexpected destination edge")
    require(edge["adapter"]["kind"] == "signed_saturating_cast", "unexpected bridge adapter")
    require(edge["adapter"]["from_bits"] == artifact["bridge"]["from_bits"], "bridge input width mismatch")
    require(edge["adapter"]["to_bits"] == artifact["bridge"]["to_bits"], "bridge output width mismatch")
    require(ir["backend"]["wrapper"] == "composed_generated.sv", "unsupported wrapper")
    require(ir["backend"]["testbench"] == "tb_composed_generated.sv", "unsupported testbench")
    topology = ir["device_topology"]
    require(topology["version"] == 1, "unsupported topology version")
    require(len(topology["devices"]) >= 1, "device topology must have at least one device")
    device_ids = {device["id"] for device in topology["devices"]}
    placement = ir["placement"]
    require(placement["device"] in device_ids, "placement device missing from topology")
    require(placement["partition_kind"] in {"full_op", "layer_block", "tensor_shard"}, "unsupported partition kind")
    require(len(artifact["test_vectors"]) == ir["verification"]["test_vector_count"], "test vector count mismatch")
    vec = artifact["test_vectors"][0]
    require(len(vec["input"]) == ir["shape"]["input_dim"], "input dimension mismatch")
    require(len(vec["expected"]) == ir["shape"]["output_dim"], "output dimension mismatch")
    print(f"validated {out_dir / 'composed_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
