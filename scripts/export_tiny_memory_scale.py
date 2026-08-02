#!/usr/bin/env python3
"""Export a scaled local-memory probe for the tiny autoregressive partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import hex_signed


MEMORY_FILES = {
    "embedding": "chip0_embedding_scale.mem",
    "block0_weight": "chip0_block0_weight_scale.mem",
    "block1_weight": "chip1_block1_weight_scale.mem",
    "lm_head_weight": "chip1_lm_head_weight_scale.mem",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def value_at(memory_id: str, row: int, col: int) -> int:
    salts = {
        "embedding": 7,
        "block0_weight": 19,
        "block1_weight": 43,
        "lm_head_weight": 61,
    }
    return ((row * 17 + col * 29 + salts[memory_id]) % 255) - 127


def memory_shape(memory_id: str, vocab: int, hidden: int) -> dict:
    if memory_id in {"embedding", "lm_head_weight"}:
        return {"rows": vocab, "cols": hidden}
    return {"rows": hidden, "cols": hidden}


def memory_manifest(vocab: int, hidden: int) -> dict:
    owners = {
        "embedding": "chip0",
        "block0_weight": "chip0",
        "block1_weight": "chip1",
        "lm_head_weight": "chip1",
    }
    layouts = {
        "embedding": "row_major_token_dim",
        "block0_weight": "row_major_out_in",
        "block1_weight": "row_major_out_in",
        "lm_head_weight": "row_major_token_dim",
    }
    return {
        memory_id: {
            "file": MEMORY_FILES[memory_id],
            "device": owners[memory_id],
            "shape": memory_shape(memory_id, vocab, hidden),
            "layout": layouts[memory_id],
        }
        for memory_id in MEMORY_FILES
    }


def memory_banks(vocab: int, hidden: int) -> dict:
    memories = memory_manifest(vocab, hidden)
    stage_order = ["embedding", "block0_weight", "block1_weight", "lm_head_weight"]
    banks = []
    for bank_id, memory_id in enumerate(stage_order):
        manifest = memories[memory_id]
        shape = manifest["shape"]
        banks.append(
            {
                "id": f"bank{bank_id}_{memory_id}",
                "memory": memory_id,
                "device": manifest["device"],
                "read_ports": 1,
                "write_ports": 0,
                "read_latency_cycles": 1,
                "storage": "synchronous_readmemh_rom",
                "capacity_bytes": shape["rows"] * shape["cols"],
            }
        )
    device_read_ports = {}
    for bank in banks:
        device_read_ports[bank["device"]] = device_read_ports.get(bank["device"], 0) + bank["read_ports"]
    return {
        "scheme": "one_bank_per_logical_memory",
        "banks": banks,
        "device_read_ports_per_cycle": device_read_ports,
        "max_parallel_reads_per_cycle": sum(bank["read_ports"] for bank in banks),
        "schedule_slots": [
            {
                "cycle": 0,
                "reads": [
                    {"bank": f"bank{idx}_{memory_id}", "memory": memory_id}
                    for idx, memory_id in enumerate(stage_order)
                ],
            }
        ],
        "rtl_observable": {
            "traffic_counter_increment_per_step_en": len(stage_order),
            "probe_cycles_in_testbench": 16,
            "expected_testbench_traffic_counter": len(stage_order) * 16,
        },
    }


def bandwidth(vocab: int, hidden: int, steps: int) -> dict:
    per_token_reads = {
        "embedding": hidden,
        "block0_weight": hidden * hidden,
        "block1_weight": hidden * hidden,
        "lm_head_weight": vocab * hidden,
    }
    total_reads = {memory_id: count * steps for memory_id, count in per_token_reads.items()}
    total_read_bytes = sum(total_reads.values())
    return {
        "backend": "scaled_sync_rom_probe",
        "read_granularity": {"dtype": "signed_int8", "bits": 8, "bytes": 1},
        "per_token_reads": per_token_reads,
        "total_reads": total_reads,
        "per_token_read_bytes": sum(per_token_reads.values()),
        "total_read_bytes": total_read_bytes,
        "hidden_packet_bytes_per_token": hidden,
        "hidden_packet_total_bytes": hidden * steps,
        "parallel_probe_reads_per_cycle": 4,
        "minimum_probe_read_cycles_per_token_at_declared_ports": (sum(per_token_reads.values()) + 3) // 4,
        "minimum_probe_read_cycles_total_at_declared_ports": (total_read_bytes + 3) // 4,
    }


def memory_tiers() -> dict:
    return {
        "active_tier": "local_fpga_bram",
        "tiers": {
            "local_fpga_bram": {
                "role": "current_weight_owner_storage",
                "read_latency_cycles": 1,
                "issue_interval_cycles": 1,
                "placement": "inside_logical_fpga_partition",
                "mapping_check": "ECP5_DP16KD",
            },
            "board_memory": {
                "role": "future_capacity_extension",
                "read_latency_cycles": 8,
                "issue_interval_cycles": 8,
                "placement": "same_board_as_compute_partition",
                "mapping_check": "projected_latency_model",
            },
            "inter_chip_link": {
                "role": "hidden_state_packet_transport_only",
                "read_latency_cycles": 16,
                "issue_interval_cycles": 16,
                "placement": "between_logical_devices",
                "mapping_check": "projected_packet_latency_model",
            },
        },
    }


def arbitration_schedule(vocab: int, hidden: int, steps: int) -> dict:
    reads = bandwidth(vocab, hidden, steps)["per_token_reads"]
    packet_bytes = bandwidth(vocab, hidden, steps)["hidden_packet_total_bytes"]
    tiers = memory_tiers()["tiers"]
    chip0_reads = reads["embedding"] + reads["block0_weight"]
    chip1_reads = reads["block1_weight"] + reads["lm_head_weight"]
    cycles_per_token = max(chip0_reads, chip1_reads)
    total_cycles = cycles_per_token * steps
    total_chip0_reads = chip0_reads * steps
    total_chip1_reads = chip1_reads * steps
    return {
        "kind": "serialized_per_device_bank_arbitration",
        "assumption": "one_read_issue_port_per_device_shared_across_local_banks",
        "issue_ports_per_device": {"chip0": 1, "chip1": 1},
        "per_token_reads_by_device": {"chip0": chip0_reads, "chip1": chip1_reads},
        "cycles_per_token": cycles_per_token,
        "cycles_total": total_cycles,
        "bottleneck_device": "chip1",
        "per_token_idle_cycles_by_device": {
            "chip0": cycles_per_token - chip0_reads,
            "chip1": cycles_per_token - chip1_reads,
        },
        "utilization_basis_points_by_device": {
            "chip0": (chip0_reads * 10000) // cycles_per_token,
            "chip1": (chip1_reads * 10000) // cycles_per_token,
        },
        "phases": [
            {"device": "chip0", "order": ["embedding", "block0_weight"], "reads": chip0_reads},
            {"device": "chip1", "order": ["block1_weight", "lm_head_weight"], "reads": chip1_reads},
        ],
        "rtl_observable": {
            "start": "arb_start",
            "busy": "arb_busy",
            "done": "arb_done",
            "cycles": "arbitration_cycles",
            "chip0_issue_count": "chip0_issue_count",
            "chip1_issue_count": "chip1_issue_count",
            "chip0_idle_cycles": "chip0_idle_cycles",
            "chip1_idle_cycles": "chip1_idle_cycles",
            "expected_cycles": total_cycles,
            "expected_chip0_issue_count": total_chip0_reads,
            "expected_chip1_issue_count": total_chip1_reads,
            "expected_chip0_idle_cycles": total_cycles - total_chip0_reads,
            "expected_chip1_idle_cycles": total_cycles - total_chip1_reads,
        },
        "comparison": {
            "declared_bank_ports_cycles_per_token": bandwidth(vocab, hidden, steps)["minimum_probe_read_cycles_per_token_at_declared_ports"],
            "serialized_slowdown_vs_declared_bank_ports_x100": (cycles_per_token * 100) // bandwidth(vocab, hidden, steps)["minimum_probe_read_cycles_per_token_at_declared_ports"],
        },
        "tier_projections": {
            "local_fpga_bram_cycles_total": total_cycles * tiers["local_fpga_bram"]["issue_interval_cycles"],
            "board_memory_cycles_total": total_cycles * tiers["board_memory"]["issue_interval_cycles"],
            "inter_chip_hidden_packet_cycles_total": packet_bytes * tiers["inter_chip_link"]["issue_interval_cycles"],
        },
    }


def build_artifact(vocab: int, hidden: int, steps: int) -> dict:
    memories = memory_manifest(vocab, hidden)
    total_capacity = 0
    for item in memories.values():
        total_capacity += item["shape"]["rows"] * item["shape"]["cols"]
    return {
        "source": "tiny_autoregressive_scaled_memory_probe",
        "model": {
            "kind": "deterministic_memory_scale_probe",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "layers": 2,
            "quantization": "signed_int8_weights_and_activations",
        },
        "memories": memories,
        "capacity": {
            "total_int8_values": total_capacity,
            "total_bytes": total_capacity,
            "embedding_bytes": vocab * hidden,
            "block0_weight_bytes": hidden * hidden,
            "block1_weight_bytes": hidden * hidden,
            "lm_head_weight_bytes": vocab * hidden,
        },
        "memory_banking": memory_banks(vocab, hidden),
        "memory_tiers": memory_tiers(),
        "bandwidth": bandwidth(vocab, hidden, steps),
        "arbitration_schedule": arbitration_schedule(vocab, hidden, steps),
        "partitioning": {
            "strategy": "two_block_layer_pipeline",
            "blocks": [
                {"id": "tiny_block0", "device": "chip0", "node_ids": ["embedding", "block0_linear"]},
                {"id": "tiny_block1", "device": "chip1", "node_ids": ["block1_linear", "lm_head"]},
            ],
            "inter_block_edges": ["e_block0_hidden_packet"],
        },
        "backend": {
            "wrapper": "tiny_autoregressive_memory_scale_generated.sv",
            "testbench": "tb_tiny_autoregressive_memory_scale_generated.sv",
            "memory_storage": "readmemh_sync",
        },
    }


def build_ir(artifact: dict) -> dict:
    return {
        "ir_version": 1,
        "op": "tiny_autoregressive_memory_scale_probe",
        "name": "tiny.autoregressive.memory.scale",
        "shape": {
            "vocab_size": artifact["model"]["vocab_size"],
            "hidden_size": artifact["model"]["hidden_size"],
        },
        "memories": artifact["memories"],
        "capacity": artifact["capacity"],
        "memory_banking": artifact["memory_banking"],
        "memory_tiers": artifact["memory_tiers"],
        "schedule": {
            "kind": "parallel_synchronous_memory_probe",
            "weight_location": "local_to_partition",
            "inter_block_transport": "hidden_state_packet",
            "bandwidth": artifact["bandwidth"],
            "memory_banking": artifact["memory_banking"],
            "memory_tiers": artifact["memory_tiers"],
            "arbitration_schedule": artifact["arbitration_schedule"],
        },
        "partitioning": artifact["partitioning"],
        "backend": artifact["backend"],
    }


def render_wrapper(artifact: dict) -> str:
    vocab = artifact["model"]["vocab_size"]
    hidden = artifact["model"]["hidden_size"]
    steps = artifact["bandwidth"]["hidden_packet_total_bytes"] // hidden
    arbitration = artifact["arbitration_schedule"]
    tier_projections = arbitration["tier_projections"]
    token_w = max(1, (vocab - 1).bit_length())
    dim_w = max(1, (hidden - 1).bit_length())
    return f"""`timescale 1ns/1ps

module tiny_autoregressive_memory_scale_generated #(
    parameter int VOCAB = {vocab},
    parameter int DIM = {hidden},
    parameter int TOKEN_W = {token_w},
    parameter int DIM_ADDR_W = {dim_w}
) (
    input  logic clk,
    input  logic reset,
    input  logic step_en,
    input  logic arb_start,
    input  logic [1:0] tier_select,
    input  logic [TOKEN_W-1:0] seed_token,
    output logic signed [7:0] embedding_value,
    output logic signed [7:0] block0_weight_value,
    output logic signed [7:0] block1_weight_value,
    output logic signed [7:0] lm_head_weight_value,
    output logic [31:0] traffic_counter,
    output logic [31:0] checksum,
    output logic arb_busy,
    output logic arb_done,
    output logic [31:0] arbitration_cycles,
    output logic [31:0] chip0_issue_count,
    output logic [31:0] chip1_issue_count,
    output logic [31:0] chip0_idle_cycles,
    output logic [31:0] chip1_idle_cycles,
    output logic [31:0] local_bram_projected_cycles,
    output logic [31:0] board_memory_projected_cycles,
    output logic [31:0] inter_chip_projected_cycles,
    output logic [31:0] selected_tier_projected_cycles
);

    localparam int EMBED_COUNT = VOCAB * DIM;
    localparam int BLOCK_WEIGHT_COUNT = DIM * DIM;
    localparam int LM_HEAD_COUNT = VOCAB * DIM;
    localparam logic [31:0] ARB_CHIP0_READS = 32'd{arbitration["per_token_reads_by_device"]["chip0"] * steps};
    localparam logic [31:0] ARB_CHIP1_READS = 32'd{arbitration["per_token_reads_by_device"]["chip1"] * steps};
    localparam logic [31:0] ARB_TOTAL_CYCLES = 32'd{arbitration["cycles_total"]};
    localparam logic [31:0] LOCAL_BRAM_PROJECTED_CYCLES = 32'd{tier_projections["local_fpga_bram_cycles_total"]};
    localparam logic [31:0] BOARD_MEMORY_PROJECTED_CYCLES = 32'd{tier_projections["board_memory_cycles_total"]};
    localparam logic [31:0] INTER_CHIP_PROJECTED_CYCLES = 32'd{tier_projections["inter_chip_hidden_packet_cycles_total"]};

    logic signed [7:0] embedding_mem [0:EMBED_COUNT-1];
    logic signed [7:0] block0_weight_mem [0:BLOCK_WEIGHT_COUNT-1];
    logic signed [7:0] block1_weight_mem [0:BLOCK_WEIGHT_COUNT-1];
    logic signed [7:0] lm_head_weight_mem [0:LM_HEAD_COUNT-1];
    logic [TOKEN_W-1:0] token_idx;
    logic [TOKEN_W-1:0] out_token_idx;
    logic [DIM_ADDR_W-1:0] row_idx;
    logic [DIM_ADDR_W-1:0] col_idx;

    always_comb begin
        local_bram_projected_cycles = LOCAL_BRAM_PROJECTED_CYCLES;
        board_memory_projected_cycles = BOARD_MEMORY_PROJECTED_CYCLES;
        inter_chip_projected_cycles = INTER_CHIP_PROJECTED_CYCLES;
        case (tier_select)
            2'd0: selected_tier_projected_cycles = LOCAL_BRAM_PROJECTED_CYCLES;
            2'd1: selected_tier_projected_cycles = BOARD_MEMORY_PROJECTED_CYCLES;
            2'd2: selected_tier_projected_cycles = INTER_CHIP_PROJECTED_CYCLES;
            default: selected_tier_projected_cycles = LOCAL_BRAM_PROJECTED_CYCLES;
        endcase
    end

    initial begin
        $readmemh("{MEMORY_FILES["embedding"]}", embedding_mem);
        $readmemh("{MEMORY_FILES["block0_weight"]}", block0_weight_mem);
        $readmemh("{MEMORY_FILES["block1_weight"]}", block1_weight_mem);
        $readmemh("{MEMORY_FILES["lm_head_weight"]}", lm_head_weight_mem);
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            token_idx <= seed_token;
            out_token_idx <= '0;
            row_idx <= '0;
            col_idx <= '0;
            embedding_value <= '0;
            block0_weight_value <= '0;
            block1_weight_value <= '0;
            lm_head_weight_value <= '0;
            traffic_counter <= '0;
            checksum <= '0;
            arb_busy <= 1'b0;
            arb_done <= 1'b0;
            arbitration_cycles <= '0;
            chip0_issue_count <= '0;
            chip1_issue_count <= '0;
            chip0_idle_cycles <= '0;
            chip1_idle_cycles <= '0;
        end else if (step_en) begin
            arb_done <= 1'b0;
            embedding_value <= embedding_mem[int'(token_idx) * DIM + int'(col_idx)];
            block0_weight_value <= block0_weight_mem[int'(row_idx) * DIM + int'(col_idx)];
            block1_weight_value <= block1_weight_mem[int'(row_idx) * DIM + int'(col_idx)];
            lm_head_weight_value <= lm_head_weight_mem[int'(out_token_idx) * DIM + int'(col_idx)];
            traffic_counter <= traffic_counter + 32'd4;
            checksum <= checksum ^
                {{24'd0, embedding_value}} ^
                {{24'd0, block0_weight_value}} ^
                {{24'd0, block1_weight_value}} ^
                {{24'd0, lm_head_weight_value}};

            if (col_idx == DIM_ADDR_W'(DIM - 1)) begin
                col_idx <= '0;
                if (row_idx == DIM_ADDR_W'(DIM - 1)) begin
                    row_idx <= '0;
                end else begin
                    row_idx <= row_idx + 1'b1;
                end
                if (out_token_idx == TOKEN_W'(VOCAB - 1)) begin
                    out_token_idx <= '0;
                end else begin
                    out_token_idx <= out_token_idx + 1'b1;
                end
            end else begin
                col_idx <= col_idx + 1'b1;
            end
        end else begin
            if (arb_busy) begin
                arbitration_cycles <= arbitration_cycles + 32'd1;
                if (chip0_issue_count < ARB_CHIP0_READS) begin
                    chip0_issue_count <= chip0_issue_count + 32'd1;
                end else begin
                    chip0_idle_cycles <= chip0_idle_cycles + 32'd1;
                end
                if (chip1_issue_count < ARB_CHIP1_READS) begin
                    chip1_issue_count <= chip1_issue_count + 32'd1;
                end else begin
                    chip1_idle_cycles <= chip1_idle_cycles + 32'd1;
                end
                if (arbitration_cycles == ARB_TOTAL_CYCLES - 32'd1) begin
                    arb_busy <= 1'b0;
                    arb_done <= 1'b1;
                end
            end else if (arb_start) begin
                arb_busy <= 1'b1;
                arb_done <= 1'b0;
                arbitration_cycles <= '0;
                chip0_issue_count <= '0;
                chip1_issue_count <= '0;
                chip0_idle_cycles <= '0;
                chip1_idle_cycles <= '0;
            end
        end
    end
endmodule
"""


def render_tb() -> str:
    return """`timescale 1ns/1ps

module tb_tiny_autoregressive_memory_scale_generated;
    logic clk;
    logic reset;
    logic step_en;
    logic arb_start;
    logic [1:0] tier_select;
    logic [8:0] seed_token;
    logic signed [7:0] embedding_value;
    logic signed [7:0] block0_weight_value;
    logic signed [7:0] block1_weight_value;
    logic signed [7:0] lm_head_weight_value;
    logic [31:0] traffic_counter;
    logic [31:0] checksum;
    logic arb_busy;
    logic arb_done;
    logic [31:0] arbitration_cycles;
    logic [31:0] chip0_issue_count;
    logic [31:0] chip1_issue_count;
    logic [31:0] chip0_idle_cycles;
    logic [31:0] chip1_idle_cycles;
    logic [31:0] local_bram_projected_cycles;
    logic [31:0] board_memory_projected_cycles;
    logic [31:0] inter_chip_projected_cycles;
    logic [31:0] selected_tier_projected_cycles;
    logic [7:0] sample_xor;

    tiny_autoregressive_memory_scale_generated dut (
        .clk(clk),
        .reset(reset),
        .step_en(step_en),
        .arb_start(arb_start),
        .tier_select(tier_select),
        .seed_token(seed_token),
        .embedding_value(embedding_value),
        .block0_weight_value(block0_weight_value),
        .block1_weight_value(block1_weight_value),
        .lm_head_weight_value(lm_head_weight_value),
        .traffic_counter(traffic_counter),
        .checksum(checksum),
        .arb_busy(arb_busy),
        .arb_done(arb_done),
        .arbitration_cycles(arbitration_cycles),
        .chip0_issue_count(chip0_issue_count),
        .chip1_issue_count(chip1_issue_count),
        .chip0_idle_cycles(chip0_idle_cycles),
        .chip1_idle_cycles(chip1_idle_cycles),
        .local_bram_projected_cycles(local_bram_projected_cycles),
        .board_memory_projected_cycles(board_memory_projected_cycles),
        .inter_chip_projected_cycles(inter_chip_projected_cycles),
        .selected_tier_projected_cycles(selected_tier_projected_cycles)
    );

    assign sample_xor = embedding_value ^ block0_weight_value ^ block1_weight_value ^ lm_head_weight_value;

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    initial begin
        reset = 1'b1;
        step_en = 1'b0;
        arb_start = 1'b0;
        tier_select = 2'd0;
        seed_token = 9'd3;
        repeat (2) @(posedge clk);
        @(negedge clk);
        reset = 1'b0;
        step_en = 1'b1;
        repeat (16) @(posedge clk);
        @(negedge clk);
        step_en = 1'b0;
        if (traffic_counter != 32'd64) begin
            $display("FAIL traffic_counter=%0d", traffic_counter);
            $fatal;
        end
        if (^sample_xor === 1'bx) begin
            $display("FAIL sample_xor unknown");
            $fatal;
        end
        @(negedge clk);
        arb_start = 1'b1;
        @(negedge clk);
        arb_start = 1'b0;
        while (!arb_done && arbitration_cycles < 32'd400000) begin
            @(posedge clk);
        end
        @(negedge clk);
        if (!arb_done) begin
            $display("FAIL arbitration timeout cycles=%0d", arbitration_cycles);
            $fatal;
        end
        if (arb_busy) begin
            $display("FAIL arbitration still busy");
            $fatal;
        end
        if (arbitration_cycles != 32'd327680) begin
            $display("FAIL arbitration_cycles=%0d", arbitration_cycles);
            $fatal;
        end
        if (chip0_issue_count != 32'd66048 || chip1_issue_count != 32'd327680) begin
            $display("FAIL issue counts chip0=%0d chip1=%0d", chip0_issue_count, chip1_issue_count);
            $fatal;
        end
        if (chip0_idle_cycles != 32'd261632 || chip1_idle_cycles != 32'd0) begin
            $display("FAIL idle cycles chip0=%0d chip1=%0d", chip0_idle_cycles, chip1_idle_cycles);
            $fatal;
        end
        if (local_bram_projected_cycles != 32'd327680) begin
            $display("FAIL local_bram_projected_cycles=%0d", local_bram_projected_cycles);
            $fatal;
        end
        if (board_memory_projected_cycles != 32'd2621440) begin
            $display("FAIL board_memory_projected_cycles=%0d", board_memory_projected_cycles);
            $fatal;
        end
        if (inter_chip_projected_cycles != 32'd8192) begin
            $display("FAIL inter_chip_projected_cycles=%0d", inter_chip_projected_cycles);
            $fatal;
        end
        tier_select = 2'd1;
        #1;
        if (selected_tier_projected_cycles != 32'd2621440) begin
            $display("FAIL selected board tier cycles=%0d", selected_tier_projected_cycles);
            $fatal;
        end
        tier_select = 2'd2;
        #1;
        if (selected_tier_projected_cycles != 32'd8192) begin
            $display("FAIL selected inter-chip tier cycles=%0d", selected_tier_projected_cycles);
            $fatal;
        end
        $display("traffic_counter=%0d checksum=%0d", traffic_counter, checksum);
        $display("arbitration_cycles=%0d chip0_issue=%0d chip1_issue=%0d chip0_idle=%0d chip1_idle=%0d",
            arbitration_cycles, chip0_issue_count, chip1_issue_count, chip0_idle_cycles, chip1_idle_cycles);
        $display("tier_cycles local=%0d board=%0d inter_chip=%0d",
            local_bram_projected_cycles, board_memory_projected_cycles, inter_chip_projected_cycles);
        $display("PASS");
        $finish;
    end
endmodule
"""


def write_mem(path: Path, memory_id: str, rows: int, cols: int) -> None:
    values = [hex_signed(value_at(memory_id, row, col), 8) for row in range(rows) for col in range(cols)]
    path.write_text("\n".join(values) + "\n")


def write_memory_files(out_dir: Path, vocab: int, hidden: int) -> None:
    for memory_id, filename in MEMORY_FILES.items():
        shape = memory_shape(memory_id, vocab, hidden)
        write_mem(out_dir / filename, memory_id, shape["rows"], shape["cols"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("generated/tiny_autoregressive_memory_scale"))
    args = parser.parse_args()
    require(args.vocab > 1, "vocab must be greater than one")
    require(args.hidden > 1, "hidden must be greater than one")
    require(args.steps > 0, "steps must be positive")

    artifact = build_artifact(args.vocab, args.hidden, args.steps)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_memory_files(args.out_dir, args.vocab, args.hidden)
    (args.out_dir / "tiny_autoregressive_memory_scale_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "tiny_autoregressive_memory_scale_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "tiny_autoregressive_memory_scale_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_tiny_autoregressive_memory_scale_generated.sv").write_text(render_tb())
    print(f"wrote {args.out_dir}")
    print(f"vocab={args.vocab} hidden={args.hidden} total_bytes={artifact['capacity']['total_bytes']}")
    print(f"per_token_read_bytes={artifact['bandwidth']['per_token_read_bytes']}")
    print(f"banks={len(artifact['memory_banking']['banks'])} max_parallel_reads={artifact['memory_banking']['max_parallel_reads_per_cycle']}")


if __name__ == "__main__":
    main()
