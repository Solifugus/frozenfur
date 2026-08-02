#!/usr/bin/env python3
"""Validate the scaled tiny local-memory probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_tiny_memory_scale import MEMORY_FILES, arbitration_schedule, bandwidth, memory_banks, memory_shape, memory_tiers, value_at


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def read_mem(path: Path) -> list[int]:
    values = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    return [value - 256 if value >= 128 else value for value in values]


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "tiny_autoregressive_memory_scale_artifact.json").read_text())
    ir = json.loads((out_dir / "tiny_autoregressive_memory_scale_ir.json").read_text())
    require(artifact["source"] == "tiny_autoregressive_scaled_memory_probe", "bad artifact source")
    require(ir["op"] == "tiny_autoregressive_memory_scale_probe", "bad IR op")
    require(ir["backend"]["wrapper"] == "tiny_autoregressive_memory_scale_generated.sv", "bad wrapper")
    require(ir["backend"]["memory_storage"] == "readmemh_sync", "probe must use synchronous ROM storage")
    require((out_dir / ir["backend"]["wrapper"]).exists(), "missing wrapper")
    require((out_dir / ir["backend"]["testbench"]).exists(), "missing testbench")

    vocab = artifact["model"]["vocab_size"]
    hidden = artifact["model"]["hidden_size"]
    require(vocab == 512, "default scale probe expects vocab 512")
    require(hidden == 128, "default scale probe expects hidden 128")
    require(artifact["partitioning"]["blocks"][0]["device"] == "chip0", "block0 must stay on chip0")
    require(artifact["partitioning"]["blocks"][1]["device"] == "chip1", "block1 must stay on chip1")
    require(artifact["partitioning"]["inter_block_edges"] == ["e_block0_hidden_packet"], "bad inter-block edge")

    expected_bandwidth = bandwidth(vocab, hidden, 4)
    require(artifact["bandwidth"] == expected_bandwidth, "artifact bandwidth mismatch")
    require(ir["schedule"]["bandwidth"] == expected_bandwidth, "IR bandwidth mismatch")
    require(expected_bandwidth["per_token_read_bytes"] == 98432, "bad per-token read byte count")
    require(expected_bandwidth["total_read_bytes"] == 393728, "bad total read byte count")
    require(expected_bandwidth["hidden_packet_total_bytes"] == 512, "bad packet byte count")
    require(expected_bandwidth["minimum_probe_read_cycles_per_token_at_declared_ports"] == 24608, "bad per-token cycle floor")
    require(expected_bandwidth["minimum_probe_read_cycles_total_at_declared_ports"] == 98432, "bad total cycle floor")

    expected_banks = memory_banks(vocab, hidden)
    require(artifact["memory_banking"] == expected_banks, "artifact memory banking mismatch")
    require(ir["memory_banking"] == expected_banks, "IR memory banking mismatch")
    require(ir["schedule"]["memory_banking"] == expected_banks, "IR schedule banking mismatch")
    require(expected_banks["max_parallel_reads_per_cycle"] == 4, "bad parallel read count")
    require(expected_banks["device_read_ports_per_cycle"] == {"chip0": 2, "chip1": 2}, "bad per-device read ports")
    require(expected_banks["rtl_observable"]["expected_testbench_traffic_counter"] == 64, "bad traffic counter contract")

    expected_tiers = memory_tiers()
    require(artifact["memory_tiers"] == expected_tiers, "artifact memory tiers mismatch")
    require(ir["memory_tiers"] == expected_tiers, "IR memory tiers mismatch")
    require(ir["schedule"]["memory_tiers"] == expected_tiers, "IR schedule memory tiers mismatch")
    require(expected_tiers["active_tier"] == "local_fpga_bram", "bad active memory tier")
    require(expected_tiers["tiers"]["local_fpga_bram"]["issue_interval_cycles"] == 1, "bad local BRAM interval")
    require(expected_tiers["tiers"]["board_memory"]["issue_interval_cycles"] == 8, "bad board memory interval")
    require(expected_tiers["tiers"]["inter_chip_link"]["issue_interval_cycles"] == 16, "bad inter-chip interval")

    expected_arbitration = arbitration_schedule(vocab, hidden, 4)
    require(artifact["arbitration_schedule"] == expected_arbitration, "artifact arbitration schedule mismatch")
    require(ir["schedule"]["arbitration_schedule"] == expected_arbitration, "IR arbitration schedule mismatch")
    require(expected_arbitration["per_token_reads_by_device"] == {"chip0": 16512, "chip1": 81920}, "bad device read split")
    require(expected_arbitration["cycles_per_token"] == 81920, "bad arbitration cycles/token")
    require(expected_arbitration["cycles_total"] == 327680, "bad arbitration total cycles")
    require(expected_arbitration["bottleneck_device"] == "chip1", "bad arbitration bottleneck")
    require(expected_arbitration["per_token_idle_cycles_by_device"] == {"chip0": 65408, "chip1": 0}, "bad idle cycles")
    require(expected_arbitration["utilization_basis_points_by_device"] == {"chip0": 2015, "chip1": 10000}, "bad utilization")
    require(expected_arbitration["comparison"]["serialized_slowdown_vs_declared_bank_ports_x100"] == 332, "bad slowdown estimate")
    require(
        expected_arbitration["tier_projections"]
        == {
            "local_fpga_bram_cycles_total": 327680,
            "board_memory_cycles_total": 2621440,
            "inter_chip_hidden_packet_cycles_total": 8192,
        },
        "bad tier projections",
    )
    require(
        expected_arbitration["rtl_observable"]
        == {
            "start": "arb_start",
            "busy": "arb_busy",
            "done": "arb_done",
            "cycles": "arbitration_cycles",
            "chip0_issue_count": "chip0_issue_count",
            "chip1_issue_count": "chip1_issue_count",
            "chip0_idle_cycles": "chip0_idle_cycles",
            "chip1_idle_cycles": "chip1_idle_cycles",
            "expected_cycles": 327680,
            "expected_chip0_issue_count": 66048,
            "expected_chip1_issue_count": 327680,
            "expected_chip0_idle_cycles": 261632,
            "expected_chip1_idle_cycles": 0,
        },
        "bad RTL arbitration observability contract",
    )

    expected_capacity = {
        "total_int8_values": 163840,
        "total_bytes": 163840,
        "embedding_bytes": 65536,
        "block0_weight_bytes": 16384,
        "block1_weight_bytes": 16384,
        "lm_head_weight_bytes": 65536,
    }
    require(artifact["capacity"] == expected_capacity, "capacity mismatch")
    require(ir["capacity"] == expected_capacity, "IR capacity mismatch")

    for memory_id, filename in MEMORY_FILES.items():
        shape = memory_shape(memory_id, vocab, hidden)
        manifest = artifact["memories"][memory_id]
        require(manifest["shape"] == shape, f"bad shape for {memory_id}")
        path = out_dir / filename
        require(path.exists(), f"missing memory file {filename}")
        values = read_mem(path)
        require(len(values) == shape["rows"] * shape["cols"], f"bad memory length for {memory_id}")
        check_indices = [0, len(values) // 2, len(values) - 1]
        for idx in check_indices:
            row = idx // shape["cols"]
            col = idx % shape["cols"]
            require(values[idx] == value_at(memory_id, row, col), f"bad value in {memory_id} at {idx}")

    print(f"validated {out_dir / 'tiny_autoregressive_memory_scale_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
