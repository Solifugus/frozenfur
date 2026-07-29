#!/usr/bin/env python3
"""Validate the first canonical linear IR artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def signed_range(bits: int) -> tuple[int, int]:
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def validate(out_dir: Path) -> None:
    artifact_path = out_dir / "linear_artifact.json"
    ir_path = out_dir / "linear_ir.json"
    artifact = json.loads(artifact_path.read_text())
    ir = json.loads(ir_path.read_text())

    require(ir["ir_version"] == 1, "unsupported linear IR version")
    require(ir["op"] == "linear", "IR op must be linear")
    require(ir["source"]["tensor_name"] == artifact["tensor_name"], "tensor name mismatch")
    require(ir["shape"]["in_dim"] == artifact["in_dim"], "in_dim mismatch")
    require(ir["shape"]["out_dim"] == artifact["out_dim"], "out_dim mismatch")

    numeric = ir["numeric"]
    require(numeric["input"]["bits"] == artifact["input_width"], "input width mismatch")
    require(numeric["weight"]["bits"] == artifact["weight_width"], "weight width mismatch")
    require(numeric["bias"]["bits"] == artifact["acc_width"], "bias width mismatch")
    require(numeric["accumulator"]["bits"] == artifact["acc_width"], "accumulator width mismatch")
    require(numeric["output"]["bits"] == artifact["output_width"], "output width mismatch")
    for name, spec in numeric.items():
        require(spec["dtype"] == "int", f"{name} dtype must be int")
        require(spec["signed"] is True, f"{name} must be signed")

    weights = artifact["weights_int8"]
    bias = artifact["bias_int32"]
    require(len(weights) == artifact["out_dim"], "weight row count mismatch")
    require(all(len(row) == artifact["in_dim"] for row in weights), "weight column count mismatch")
    require(len(bias) == artifact["out_dim"], "bias count mismatch")

    weight_min, weight_max = signed_range(artifact["weight_width"])
    bias_min, bias_max = signed_range(artifact["acc_width"])
    for row in weights:
        for value in row:
            require(weight_min <= value <= weight_max, f"weight out of range: {value}")
    for value in bias:
        require(bias_min <= value <= bias_max, f"bias out of range: {value}")

    quant = ir["quantization"]
    require(quant["scheme"] == "symmetric_per_tensor", "unexpected quantization scheme")
    require(quant["requantize"]["shift"] == artifact["shift"], "shift mismatch")
    require(quant["requantize"]["saturate"] is True, "requantize must saturate")

    schedule = ir["schedule"]
    require(schedule["kind"] == "single_mac_serial", "unexpected schedule")
    require(schedule["loop_order"] == ["out_dim", "in_dim"], "unexpected loop order")
    require(schedule["cycles_per_output"] == artifact["in_dim"], "cycles_per_output mismatch")
    require(schedule["cycles_total"] == artifact["in_dim"] * artifact["out_dim"], "cycles_total mismatch")

    memory = ir["memory"]
    require(memory["weight"]["layout"] == "row_major", "unsupported weight layout")
    require(memory["weight"]["storage"] == "generated_case_rom", "unsupported weight storage")
    require(memory["weight"]["address"] == ["row", "col"], "unsupported weight address")
    require(memory["weight"]["elements"] == artifact["in_dim"] * artifact["out_dim"], "weight element count mismatch")
    require(memory["bias"]["layout"] == "row_major", "unsupported bias layout")
    require(memory["bias"]["storage"] == "generated_case_rom", "unsupported bias storage")
    require(memory["bias"]["address"] == ["row"], "unsupported bias address")
    require(memory["bias"]["elements"] == artifact["out_dim"], "bias element count mismatch")

    backend = ir["backend"]
    require(backend["engine"] == "rtl/qlinear_engine.sv", "unsupported backend engine")
    require(backend["wrapper"] == "qlinear_generated.sv", "unsupported backend wrapper")
    require(backend["testbench"] == "tb_qlinear_generated.sv", "unsupported backend testbench")

    topology = ir["device_topology"]
    require(topology["version"] == 1, "unsupported topology version")
    require(len(topology["devices"]) >= 1, "device topology must have at least one device")
    device_ids = {device["id"] for device in topology["devices"]}
    placement = ir["placement"]
    require(placement["device"] in device_ids, "placement device missing from topology")
    require(placement["partition_kind"] in {"full_op", "layer_block", "tensor_shard"}, "unsupported partition kind")
    require(placement["shard"]["count"] >= 1, "invalid shard count")
    require(0 <= placement["shard"]["index"] < placement["shard"]["count"], "invalid shard index")

    require(len(artifact["test_vectors"]) == ir["verification"]["test_vector_count"], "test vector count mismatch")
    print(f"validated {ir_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
