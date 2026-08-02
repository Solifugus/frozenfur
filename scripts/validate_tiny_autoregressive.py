#!/usr/bin/env python3
"""Validate the tiny partition-aware autoregressive artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_tiny_autoregressive import DIM, TOKEN_W, VOCAB, embedding_value, lm_head_value, memory_bandwidth, run_reference, weight_value


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "tiny_autoregressive_artifact.json").read_text())
    ir = json.loads((out_dir / "tiny_autoregressive_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported IR version")
    require(ir["op"] == "tiny_autoregressive_model", "unexpected op")
    require(artifact["source"] == "tiny_autoregressive_partitioned", "unexpected artifact source")
    require(ir["backend"]["wrapper"] == "tiny_autoregressive_generated.sv", "unexpected wrapper")
    require(ir["backend"]["testbench"] == "tb_tiny_autoregressive_generated.sv", "unexpected testbench")
    require(ir["backend"]["serial_wrapper"] == "tiny_autoregressive_serial_generated.sv", "unexpected serial wrapper")
    require(ir["backend"]["serial_testbench"] == "tb_tiny_autoregressive_serial_generated.sv", "unexpected serial testbench")
    require(ir["backend"]["serial_rom_wrapper"] == "tiny_autoregressive_serial_rom_generated.sv", "unexpected serial ROM wrapper")
    require(ir["backend"]["serial_rom_testbench"] == "tb_tiny_autoregressive_serial_rom_generated.sv", "unexpected serial ROM testbench")
    require((out_dir / ir["backend"]["serial_wrapper"]).exists(), "missing serial wrapper")
    require((out_dir / ir["backend"]["serial_testbench"]).exists(), "missing serial testbench")
    require((out_dir / ir["backend"]["serial_rom_wrapper"]).exists(), "missing serial ROM wrapper")
    require((out_dir / ir["backend"]["serial_rom_testbench"]).exists(), "missing serial ROM testbench")

    model = artifact["model"]
    require(model["vocab_size"] == VOCAB, "bad vocab size")
    require(model["hidden_size"] == DIM, "bad hidden size")
    require(model["layers"] == 2, "expected two tiny layers")
    require(artifact["numeric"]["token_bits"] == TOKEN_W, "bad token width")
    require(artifact["numeric"]["activation_bits"] == 8, "bad activation width")
    require(artifact["numeric"]["weight_bits"] == 8, "bad weight width")

    partitioning = artifact["partitioning"]
    require(partitioning["strategy"] == "two_block_layer_pipeline", "bad partition strategy")
    require(len(partitioning["blocks"]) == 2, "expected two blocks")
    require(partitioning["blocks"][0]["device"] == "chip0", "block0 must be on chip0")
    require(partitioning["blocks"][1]["device"] == "chip1", "block1 must be on chip1")
    require(partitioning["inter_block_edges"] == ["e_block0_hidden_packet"], "bad inter-block edge")
    memories = artifact["memories"]
    require(memories["embedding"]["device"] == "chip0", "embedding memory must be on chip0")
    require(memories["block0_weight"]["device"] == "chip0", "block0 memory must be on chip0")
    require(memories["block1_weight"]["device"] == "chip1", "block1 memory must be on chip1")
    require(memories["lm_head_weight"]["device"] == "chip1", "lm_head memory must be on chip1")

    edge = ir["edges"][0]
    require(edge["id"] == "e_block0_hidden_packet", "bad packet edge id")
    require(edge["transport"]["kind"] == "hidden_state_packet", "edge must be packetized")
    require(edge["transport"]["source_device"] == "chip0", "bad packet source")
    require(edge["transport"]["dest_device"] == "chip1", "bad packet dest")
    require(edge["transport"]["packet_format"] == {"format": "signed_int", "bits": 8, "dim": DIM}, "bad packet format")

    vec = artifact["test_vectors"][0]
    expected = run_reference(vec["seed_token"], vec["steps"])
    require(vec["generated_tokens"] == expected["generated_tokens"], "generated token mismatch")
    require(vec["traces"] == expected["traces"], "trace mismatch")
    require(all(0 <= token < VOCAB for token in vec["generated_tokens"]), "token out of range")
    require(ir["schedule"]["kind"] == "autoregressive_token_loop", "bad schedule")
    require("serial_reused_datapath" in ir["schedule"]["available_backends"], "serial backend not advertised")
    require("serial_local_rom" in ir["schedule"]["available_backends"], "serial ROM backend not advertised")
    require(ir["schedule"]["weight_location"] == "local_to_partition", "weights must be local to partition")
    require(ir["schedule"]["inter_block_transport"] == "hidden_state_packet", "bad inter-block transport")
    expected_bandwidth = memory_bandwidth(vec["steps"])
    require(artifact["bandwidth"] == expected_bandwidth, "artifact bandwidth mismatch")
    require(ir["schedule"]["bandwidth"] == expected_bandwidth, "IR schedule bandwidth mismatch")
    require(expected_bandwidth["per_token_read_bytes"] == 264, "bad per-token read byte count")
    require(expected_bandwidth["total_read_bytes"] == 1056, "bad total read byte count")
    require(expected_bandwidth["hidden_packet_total_bytes"] == 32, "bad hidden packet byte count")
    require(expected_bandwidth["estimated_cycles"] == 1186, "bad serial ROM cycle estimate")
    expected_memories = {
        "embedding": [embedding_value(token, idx) for token in range(VOCAB) for idx in range(DIM)],
        "block0_weight": [weight_value(0, row, col) for row in range(DIM) for col in range(DIM)],
        "block1_weight": [weight_value(1, row, col) for row in range(DIM) for col in range(DIM)],
        "lm_head_weight": [lm_head_value(token, idx) for token in range(VOCAB) for idx in range(DIM)],
    }
    for key, values in expected_memories.items():
        path = out_dir / memories[key]["file"]
        require(path.exists(), f"missing memory file {key}")
        got = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
        got = [value - 256 if value >= 128 else value for value in got]
        require(got == values, f"memory contents mismatch for {key}")
    print(f"validated {out_dir / 'tiny_autoregressive_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
