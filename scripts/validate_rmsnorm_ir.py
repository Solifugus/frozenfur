#!/usr/bin/env python3
"""Validate generated RMSNorm IR against its artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "rmsnorm_artifact.json").read_text())
    ir = json.loads((out_dir / "rmsnorm_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported RMSNorm IR version")
    require(ir["op"] == "rmsnorm", "IR op must be rmsnorm")
    require(ir["source"]["tensor_name"] == artifact["tensor_name"], "tensor name mismatch")
    require(ir["shape"]["dim"] == artifact["dim"], "dim mismatch")
    require(ir["numeric"]["input"]["bits"] == artifact["input_width"], "input width mismatch")
    require(ir["numeric"]["weight"]["bits"] == artifact["weight_width"], "weight width mismatch")
    require(ir["numeric"]["accumulator"]["bits"] == artifact["acc_width"], "accumulator width mismatch")
    require(ir["numeric"]["output"]["bits"] == artifact["output_width"], "output width mismatch")
    require(ir["normalization"]["denominator"] == "power2_mean_square_shift", "unsupported denominator")
    schedule = ir["schedule"]
    require(schedule["kind"] in {"serial", "parallel_static"}, "unsupported RMSNorm schedule")
    if schedule["kind"] == "serial":
        require(schedule["reduction"] == "serial", "serial schedule must use serial reduction")
        require(schedule["output"] == "serial", "serial schedule must use serial output")
        require(schedule["handshake"] == "start_busy_done", "serial schedule must expose busy")
        expected_engine = "rtl/rmsnorm_serial_engine.sv"
    else:
        require(schedule["reduction"] == "parallel", "parallel schedule must use parallel reduction")
        require(schedule["output"] == "parallel", "parallel schedule must use parallel output")
        require(schedule["handshake"] == "start_done", "parallel schedule must use start/done")
        expected_engine = "rtl/rmsnorm_engine.sv"
    require(ir["memory"]["weight"]["elements"] == artifact["dim"], "weight element count mismatch")
    require(ir["backend"]["engine"] == expected_engine, "backend engine does not match schedule")
    require(ir["backend"]["wrapper"] == "rmsnorm_generated.sv", "unsupported wrapper")
    require(ir["backend"]["testbench"] == "tb_rmsnorm_generated.sv", "unsupported testbench")
    topology = ir["device_topology"]
    require(topology["version"] == 1, "unsupported topology version")
    require(len(topology["devices"]) >= 1, "device topology must have at least one device")
    device_ids = {device["id"] for device in topology["devices"]}
    placement = ir["placement"]
    require(placement["device"] in device_ids, "placement device missing from topology")
    require(placement["partition_kind"] in {"full_op", "layer_block", "tensor_shard"}, "unsupported partition kind")
    require(placement["shard"]["count"] >= 1, "invalid shard count")
    require(0 <= placement["shard"]["index"] < placement["shard"]["count"], "invalid shard index")
    require(len(artifact["weights_q8"]) == artifact["dim"], "weight count mismatch")
    require(len(artifact["test_vectors"]) == ir["verification"]["test_vector_count"], "test vector count mismatch")
    print(f"validated {out_dir / 'rmsnorm_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
