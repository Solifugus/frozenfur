#!/usr/bin/env python3
"""Export a tiny partition-aware autoregressive model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import hex_signed, sv_int


VOCAB = 16
DIM = 8
STEPS = 4
TOKEN_W = 4
SHIFT0 = 5
SHIFT1 = 5
LOGIT_SHIFT = 4

MEMORY_FILES = {
    "embedding": "chip0_embedding.mem",
    "block0": "chip0_block0_weight.mem",
    "block1": "chip1_block1_weight.mem",
    "lm_head": "chip1_lm_head_weight.mem",
}


def serial_cycles(steps: int) -> int:
    cycles_per_token = DIM + (DIM * (DIM + 1)) + (DIM * (DIM + 1)) + (VOCAB * (DIM + 1))
    return steps * cycles_per_token + 2


def memory_bandwidth(steps: int) -> dict:
    per_token_reads = {
        "embedding": DIM,
        "block0_weight": DIM * DIM,
        "block1_weight": DIM * DIM,
        "lm_head_weight": VOCAB * DIM,
    }
    total_reads = {name: count * steps for name, count in per_token_reads.items()}
    per_token_total = sum(per_token_reads.values())
    total_read_bytes = sum(total_reads.values())
    return {
        "backend": "serial_rom",
        "read_granularity": {"dtype": "signed_int8", "bits": 8, "bytes": 1},
        "read_ports_assumed_per_active_memory": 1,
        "per_token_reads": per_token_reads,
        "total_reads": total_reads,
        "per_token_read_bytes": per_token_total,
        "total_read_bytes": total_read_bytes,
        "hidden_packet_bytes_per_token": DIM,
        "hidden_packet_total_bytes": DIM * steps,
        "estimated_cycles": serial_cycles(steps),
        "notes": [
            "Only one serial ROM stage is active at a time in the current schedule.",
            "Weights stay local to the owning partition; only hidden-state packets cross devices.",
        ],
    }


def sat8(value: int) -> int:
    return max(-128, min(127, value))


def embedding_value(token: int, idx: int) -> int:
    return ((token * 17 + idx * 29 + 7) % 129) - 64


def weight_value(stage: int, row: int, col: int) -> int:
    return ((stage * 43 + row * 19 + col * 23 + 11) % 17) - 8


def lm_head_value(token: int, idx: int) -> int:
    return ((token * 13 + idx * 7 + 5) % 15) - 7


def mat_residual(vec: list[int], stage: int, shift: int) -> list[int]:
    out = []
    for row in range(DIM):
        acc = sum(weight_value(stage, row, col) * vec[col] for col in range(DIM))
        out.append(sat8(vec[row] + (acc >> shift)))
    return out


def next_token(token: int) -> tuple[int, list[int], list[int], list[int], list[int]]:
    embed = [embedding_value(token, idx) for idx in range(DIM)]
    block0 = mat_residual(embed, 0, SHIFT0)
    block1 = mat_residual(block0, 1, SHIFT1)
    logits = []
    for out_token in range(VOCAB):
        acc = sum(lm_head_value(out_token, idx) * block1[idx] for idx in range(DIM))
        logits.append(acc >> LOGIT_SHIFT)
    best = max(range(VOCAB), key=lambda idx: (logits[idx], -idx))
    return best, embed, block0, block1, logits


def run_reference(seed_token: int, steps: int) -> dict:
    token = seed_token
    generated = []
    traces = []
    for step in range(steps):
        token, embed, block0, block1, logits = next_token(token)
        generated.append(token)
        traces.append(
            {
                "step": step,
                "embedding": embed,
                "chip0_hidden_packet": block0,
                "chip1_hidden": block1,
                "logits": logits,
                "next_token": token,
            }
        )
    return {"generated_tokens": generated, "traces": traces}


def memory_manifest() -> dict:
    return {
        "embedding": {
            "file": MEMORY_FILES["embedding"],
            "device": "chip0",
            "shape": {"rows": VOCAB, "cols": DIM},
            "layout": "row_major_token_dim",
        },
        "block0_weight": {
            "file": MEMORY_FILES["block0"],
            "device": "chip0",
            "shape": {"rows": DIM, "cols": DIM},
            "layout": "row_major_out_in",
        },
        "block1_weight": {
            "file": MEMORY_FILES["block1"],
            "device": "chip1",
            "shape": {"rows": DIM, "cols": DIM},
            "layout": "row_major_out_in",
        },
        "lm_head_weight": {
            "file": MEMORY_FILES["lm_head"],
            "device": "chip1",
            "shape": {"rows": VOCAB, "cols": DIM},
            "layout": "row_major_token_dim",
        },
    }


def build_artifact(seed_token: int, steps: int) -> dict:
    reference = run_reference(seed_token, steps)
    return {
        "source": "tiny_autoregressive_partitioned",
        "model": {
            "kind": "deterministic_tiny_decoder",
            "vocab_size": VOCAB,
            "hidden_size": DIM,
            "layers": 2,
            "quantization": "signed_int8_activations_and_weights",
        },
        "numeric": {
            "token_bits": TOKEN_W,
            "activation_bits": 8,
            "weight_bits": 8,
            "logit_bits": 16,
            "block0_shift": SHIFT0,
            "block1_shift": SHIFT1,
            "logit_shift": LOGIT_SHIFT,
        },
        "memories": memory_manifest(),
        "bandwidth": memory_bandwidth(steps),
        "partitioning": {
            "version": 1,
            "strategy": "two_block_layer_pipeline",
            "blocks": [
                {"id": "tiny_block0", "device": "chip0", "node_ids": ["embedding", "block0_linear", "block0_residual"]},
                {"id": "tiny_block1", "device": "chip1", "node_ids": ["block1_linear", "block1_residual", "lm_head", "argmax"]},
            ],
            "inter_block_edges": ["e_block0_hidden_packet"],
        },
        "device_topology": {
            "version": 1,
            "devices": [
                {"id": "chip0", "kind": "logical_fpga", "role": "embedding_and_layer0_weight_owner"},
                {"id": "chip1", "kind": "logical_fpga", "role": "layer1_and_lm_head_weight_owner"},
            ],
            "links": [
                {"id": "chip0_chip1_hidden", "kind": "logical_hidden_state_link", "from": "chip0", "to": "chip1", "transport": "hidden_state_packet"}
            ],
        },
        "test_vectors": [
            {
                "seed_token": seed_token,
                "steps": steps,
                **reference,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    return {
        "ir_version": 1,
        "op": "tiny_autoregressive_model",
        "name": "tiny.autoregressive.partitioned",
        "graph": {
            "inputs": [{"id": "seed_token", "shape": {"dim": 1}, "numeric": {"dtype": "uint", "bits": TOKEN_W}}],
            "outputs": [{"id": "generated_tokens", "shape": {"dim": artifact["test_vectors"][0]["steps"]}, "numeric": {"dtype": "uint", "bits": TOKEN_W}}],
        },
        "nodes": [
            {"id": "embedding", "op": "embedding_lookup", "placement": {"device": "chip0", "block": "tiny_block0", "partition_kind": "layer_block"}},
            {"id": "block0_linear", "op": "linear", "placement": {"device": "chip0", "block": "tiny_block0", "partition_kind": "layer_block"}},
            {"id": "block0_residual", "op": "residual_add", "placement": {"device": "chip0", "block": "tiny_block0", "partition_kind": "layer_block"}},
            {"id": "block1_linear", "op": "linear", "placement": {"device": "chip1", "block": "tiny_block1", "partition_kind": "layer_block"}},
            {"id": "block1_residual", "op": "residual_add", "placement": {"device": "chip1", "block": "tiny_block1", "partition_kind": "layer_block"}},
            {"id": "lm_head", "op": "linear_logits", "placement": {"device": "chip1", "block": "tiny_block1", "partition_kind": "layer_block"}},
            {"id": "argmax", "op": "argmax", "placement": {"device": "chip1", "block": "tiny_block1", "partition_kind": "layer_block"}},
        ],
        "edges": [
            {
                "id": "e_block0_hidden_packet",
                "from": "block0_residual.output_vec",
                "to": "block1_linear.input_vec",
                "shape": {"dim": DIM},
                "numeric": {"dtype": "int", "signed": True, "bits": 8},
                "transport": {
                    "kind": "hidden_state_packet",
                    "source_device": "chip0",
                    "dest_device": "chip1",
                    "link": "chip0_chip1_hidden",
                    "packet_format": {"format": "signed_int", "bits": 8, "dim": DIM},
                },
            }
        ],
        "schedule": {
            "kind": "autoregressive_token_loop",
            "steps": artifact["test_vectors"][0]["steps"],
            "weight_location": "local_to_partition",
            "inter_block_transport": "hidden_state_packet",
            "bandwidth": artifact["bandwidth"],
            "available_backends": ["combinational_unrolled", "serial_reused_datapath", "serial_local_rom"],
        },
        "partitioning": artifact["partitioning"],
        "device_topology": artifact["device_topology"],
        "backend": {
            "wrapper": "tiny_autoregressive_generated.sv",
            "testbench": "tb_tiny_autoregressive_generated.sv",
            "serial_wrapper": "tiny_autoregressive_serial_generated.sv",
            "serial_testbench": "tb_tiny_autoregressive_serial_generated.sv",
            "serial_rom_wrapper": "tiny_autoregressive_serial_rom_generated.sv",
            "serial_rom_testbench": "tb_tiny_autoregressive_serial_rom_generated.sv",
        },
        "verification": {"reference": "tiny_autoregressive_artifact.json:test_vectors", "test_vector_count": 1},
    }


def render_wrapper(artifact: dict) -> str:
    steps = artifact["test_vectors"][0]["steps"]
    return f"""`timescale 1ns/1ps

module tiny_autoregressive_generated #(
    parameter int VOCAB = {VOCAB},
    parameter int DIM = {DIM},
    parameter int STEPS = {steps},
    parameter int TOKEN_W = {TOKEN_W}
) (
    input  logic [TOKEN_W-1:0] seed_token,
    output logic [STEPS*TOKEN_W-1:0] generated_tokens,
    output logic signed [DIM*8-1:0] last_hidden_packet
);

    function automatic int signed sat8(input int signed value);
        begin
            if (value > 127) begin
                sat8 = 127;
            end else if (value < -128) begin
                sat8 = -128;
            end else begin
                sat8 = value;
            end
        end
    endfunction

    function automatic int signed embedding_at(input int token, input int idx);
        begin
            embedding_at = ((token * 17 + idx * 29 + 7) % 129) - 64;
        end
    endfunction

    function automatic int signed weight_at(input int stage, input int row, input int col);
        begin
            weight_at = ((stage * 43 + row * 19 + col * 23 + 11) % 17) - 8;
        end
    endfunction

    function automatic int signed lm_head_at(input int token, input int idx);
        begin
            lm_head_at = ((token * 13 + idx * 7 + 5) % 15) - 7;
        end
    endfunction

    int token;
    int best_token;
    int best_logit;
    int acc;
    int logit;
    logic signed [7:0] embed_vec [0:DIM-1];
    logic signed [7:0] block0_vec [0:DIM-1];
    logic signed [7:0] block1_vec [0:DIM-1];

    always_comb begin
        token = int'(seed_token);
        generated_tokens = '0;
        last_hidden_packet = '0;
        for (int step = 0; step < STEPS; step = step + 1) begin
            for (int row = 0; row < DIM; row = row + 1) begin
                embed_vec[row] = 8'(sat8(embedding_at(token, row)));
            end
            for (int row = 0; row < DIM; row = row + 1) begin
                acc = 0;
                for (int col = 0; col < DIM; col = col + 1) begin
                    acc = acc + weight_at(0, row, col) * embed_vec[col];
                end
                block0_vec[row] = 8'(sat8(int'(embed_vec[row]) + (acc >>> {SHIFT0})));
                last_hidden_packet[row*8 +: 8] = block0_vec[row];
            end
            for (int row = 0; row < DIM; row = row + 1) begin
                acc = 0;
                for (int col = 0; col < DIM; col = col + 1) begin
                    acc = acc + weight_at(1, row, col) * block0_vec[col];
                end
                block1_vec[row] = 8'(sat8(int'(block0_vec[row]) + (acc >>> {SHIFT1})));
            end
            best_token = 0;
            best_logit = -32768;
            for (int out_token = 0; out_token < VOCAB; out_token = out_token + 1) begin
                acc = 0;
                for (int col = 0; col < DIM; col = col + 1) begin
                    acc = acc + lm_head_at(out_token, col) * block1_vec[col];
                end
                logit = acc >>> {LOGIT_SHIFT};
                if (logit > best_logit) begin
                    best_logit = logit;
                    best_token = out_token;
                end
            end
            generated_tokens[step*TOKEN_W +: TOKEN_W] = TOKEN_W'(best_token);
            token = best_token;
        end
    end
endmodule
"""


def render_tb(artifact: dict) -> str:
    vec = artifact["test_vectors"][0]
    expected = vec["generated_tokens"]
    expected_assigns = "\n".join(
        f"        expected_tokens[{idx}*TOKEN_W +: TOKEN_W] = {TOKEN_W}'d{token};"
        for idx, token in enumerate(expected)
    )
    return f"""`timescale 1ns/1ps

module tb_tiny_autoregressive_generated;
    localparam int STEPS = {vec["steps"]};
    localparam int TOKEN_W = {TOKEN_W};

    logic [TOKEN_W-1:0] seed_token;
    logic [STEPS*TOKEN_W-1:0] generated_tokens;
    logic [STEPS*TOKEN_W-1:0] expected_tokens;
    logic signed [{DIM}*8-1:0] last_hidden_packet;
    logic packet_observed;
    int errors;

    tiny_autoregressive_generated dut (
        .seed_token(seed_token),
        .generated_tokens(generated_tokens),
        .last_hidden_packet(last_hidden_packet)
    );

    assign packet_observed = ^last_hidden_packet;

    initial begin
        $dumpfile("build/tiny_autoregressive_generated.vcd");
        $dumpvars(0, tb_tiny_autoregressive_generated);
        seed_token = {TOKEN_W}'d{vec["seed_token"]};
        expected_tokens = '0;
        errors = 0;
{expected_assigns}
        #1;
        $display("packet_observed=%0d", packet_observed);
        $display("generated_tokens=%0d,%0d,%0d,%0d",
            generated_tokens[0*TOKEN_W +: TOKEN_W],
            generated_tokens[1*TOKEN_W +: TOKEN_W],
            generated_tokens[2*TOKEN_W +: TOKEN_W],
            generated_tokens[3*TOKEN_W +: TOKEN_W]);
        for (int idx = 0; idx < STEPS; idx = idx + 1) begin
            if (generated_tokens[idx*TOKEN_W +: TOKEN_W] !== expected_tokens[idx*TOKEN_W +: TOKEN_W]) begin
                $display("FAIL step=%0d got=%0d expected=%0d", idx, generated_tokens[idx*TOKEN_W +: TOKEN_W], expected_tokens[idx*TOKEN_W +: TOKEN_W]);
                errors = errors + 1;
            end
        end
        if (errors != 0) begin
            $fatal;
        end
        $display("PASS");
        $finish;
    end
endmodule
"""


def render_serial_wrapper(artifact: dict) -> str:
    steps = artifact["test_vectors"][0]["steps"]
    return f"""`timescale 1ns/1ps

module tiny_autoregressive_serial_generated #(
    parameter int VOCAB = {VOCAB},
    parameter int DIM = {DIM},
    parameter int STEPS = {steps},
    parameter int TOKEN_W = {TOKEN_W}
) (
    input  logic clk,
    input  logic reset,
    input  logic start,
    input  logic [TOKEN_W-1:0] seed_token,
    output logic busy,
    output logic done,
    output logic [STEPS*TOKEN_W-1:0] generated_tokens,
    output logic signed [DIM*8-1:0] last_hidden_packet
);

    typedef enum logic [3:0] {{
        S_IDLE,
        S_EMBED,
        S_BLOCK0_MAC,
        S_BLOCK0_STORE,
        S_BLOCK1_MAC,
        S_BLOCK1_STORE,
        S_LOGIT_MAC,
        S_LOGIT_DONE,
        S_FINISH
    }} state_t;

    state_t state;
    int token;
    int step_idx;
    int row_idx;
    int col_idx;
    int out_token_idx;
    int acc;
    int best_token;
    int best_logit;
    int current_logit;
    int current_best_token;
    int current_best_logit;
    logic signed [7:0] embed_vec [0:DIM-1];
    logic signed [7:0] block0_vec [0:DIM-1];
    logic signed [7:0] block1_vec [0:DIM-1];

    function automatic int signed sat8(input int signed value);
        begin
            if (value > 127) begin
                sat8 = 127;
            end else if (value < -128) begin
                sat8 = -128;
            end else begin
                sat8 = value;
            end
        end
    endfunction

    function automatic int signed embedding_at(input int in_token, input int idx);
        begin
            embedding_at = ((in_token * 17 + idx * 29 + 7) % 129) - 64;
        end
    endfunction

    function automatic int signed weight_at(input int stage, input int row, input int col);
        begin
            weight_at = ((stage * 43 + row * 19 + col * 23 + 11) % 17) - 8;
        end
    endfunction

    function automatic int signed lm_head_at(input int out_token, input int idx);
        begin
            lm_head_at = ((out_token * 13 + idx * 7 + 5) % 15) - 7;
        end
    endfunction

    function automatic int signed block0_mac_next(input int in_acc, input int in_row, input int in_col);
        begin
            block0_mac_next = in_acc + weight_at(0, in_row, in_col) * int'(embed_vec[in_col]);
        end
    endfunction

    function automatic int signed block1_mac_next(input int in_acc, input int in_row, input int in_col);
        begin
            block1_mac_next = in_acc + weight_at(1, in_row, in_col) * int'(block0_vec[in_col]);
        end
    endfunction

    function automatic int signed logit_mac_next(input int in_acc, input int in_token, input int in_col);
        begin
            logit_mac_next = in_acc + lm_head_at(in_token, in_col) * int'(block1_vec[in_col]);
        end
    endfunction

    always_comb begin
        current_logit = acc >>> {LOGIT_SHIFT};
        if (current_logit > best_logit) begin
            current_best_token = out_token_idx;
            current_best_logit = current_logit;
        end else begin
            current_best_token = best_token;
            current_best_logit = best_logit;
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= S_IDLE;
            token <= 0;
            step_idx <= 0;
            row_idx <= 0;
            col_idx <= 0;
            out_token_idx <= 0;
            acc <= 0;
            best_token <= 0;
            best_logit <= -32768;
            busy <= 1'b0;
            done <= 1'b0;
            generated_tokens <= '0;
            last_hidden_packet <= '0;
            for (int idx = 0; idx < DIM; idx = idx + 1) begin
                embed_vec[idx] <= '0;
                block0_vec[idx] <= '0;
                block1_vec[idx] <= '0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        token <= int'(seed_token);
                        step_idx <= 0;
                        row_idx <= 0;
                        col_idx <= 0;
                        out_token_idx <= 0;
                        acc <= 0;
                        best_token <= 0;
                        best_logit <= -32768;
                        generated_tokens <= '0;
                        last_hidden_packet <= '0;
                        state <= S_EMBED;
                    end
                end
                S_EMBED: begin
                    embed_vec[row_idx] <= 8'(sat8(embedding_at(token, row_idx)));
                    if (row_idx == DIM - 1) begin
                        row_idx <= 0;
                        col_idx <= 0;
                        acc <= 0;
                        state <= S_BLOCK0_MAC;
                    end else begin
                        row_idx <= row_idx + 1;
                    end
                end
                S_BLOCK0_MAC: begin
                    acc <= block0_mac_next(acc, row_idx, col_idx);
                    if (col_idx == DIM - 1) begin
                        state <= S_BLOCK0_STORE;
                    end else begin
                        col_idx <= col_idx + 1;
                    end
                end
                S_BLOCK0_STORE: begin
                    block0_vec[row_idx] <= 8'(sat8(int'(embed_vec[row_idx]) + (acc >>> {SHIFT0})));
                    last_hidden_packet[row_idx*8 +: 8] <= 8'(sat8(int'(embed_vec[row_idx]) + (acc >>> {SHIFT0})));
                    if (row_idx == DIM - 1) begin
                        row_idx <= 0;
                        col_idx <= 0;
                        acc <= 0;
                        state <= S_BLOCK1_MAC;
                    end else begin
                        row_idx <= row_idx + 1;
                        col_idx <= 0;
                        acc <= 0;
                        state <= S_BLOCK0_MAC;
                    end
                end
                S_BLOCK1_MAC: begin
                    acc <= block1_mac_next(acc, row_idx, col_idx);
                    if (col_idx == DIM - 1) begin
                        state <= S_BLOCK1_STORE;
                    end else begin
                        col_idx <= col_idx + 1;
                    end
                end
                S_BLOCK1_STORE: begin
                    block1_vec[row_idx] <= 8'(sat8(int'(block0_vec[row_idx]) + (acc >>> {SHIFT1})));
                    if (row_idx == DIM - 1) begin
                        out_token_idx <= 0;
                        col_idx <= 0;
                        acc <= 0;
                        best_token <= 0;
                        best_logit <= -32768;
                        state <= S_LOGIT_MAC;
                    end else begin
                        row_idx <= row_idx + 1;
                        col_idx <= 0;
                        acc <= 0;
                        state <= S_BLOCK1_MAC;
                    end
                end
                S_LOGIT_MAC: begin
                    acc <= logit_mac_next(acc, out_token_idx, col_idx);
                    if (col_idx == DIM - 1) begin
                        state <= S_LOGIT_DONE;
                    end else begin
                        col_idx <= col_idx + 1;
                    end
                end
                S_LOGIT_DONE: begin
                    best_token <= current_best_token;
                    best_logit <= current_best_logit;
                    if (out_token_idx == VOCAB - 1) begin
                        generated_tokens[step_idx*TOKEN_W +: TOKEN_W] <= TOKEN_W'(current_best_token);
                        token <= current_best_token;
                        if (step_idx == STEPS - 1) begin
                            state <= S_FINISH;
                        end else begin
                            step_idx <= step_idx + 1;
                            row_idx <= 0;
                            state <= S_EMBED;
                        end
                    end else begin
                        out_token_idx <= out_token_idx + 1;
                        col_idx <= 0;
                        acc <= 0;
                        state <= S_LOGIT_MAC;
                    end
                end
                S_FINISH: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    state <= S_IDLE;
                end
                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule
"""


def render_serial_tb(artifact: dict) -> str:
    vec = artifact["test_vectors"][0]
    expected = vec["generated_tokens"]
    expected_assigns = "\n".join(
        f"        expected_tokens[{idx}*TOKEN_W +: TOKEN_W] = {TOKEN_W}'d{token};"
        for idx, token in enumerate(expected)
    )
    return f"""`timescale 1ns/1ps

module tb_tiny_autoregressive_serial_generated;
    localparam int STEPS = {vec["steps"]};
    localparam int TOKEN_W = {TOKEN_W};

    logic clk;
    logic reset;
    logic start;
    logic [TOKEN_W-1:0] seed_token;
    logic busy;
    logic done;
    logic [STEPS*TOKEN_W-1:0] generated_tokens;
    logic [STEPS*TOKEN_W-1:0] expected_tokens;
    logic signed [{DIM}*8-1:0] last_hidden_packet;
    logic packet_observed;
    logic busy_observed;
    int errors;
    int cycles;

    tiny_autoregressive_serial_generated dut (
        .clk(clk),
        .reset(reset),
        .start(start),
        .seed_token(seed_token),
        .busy(busy),
        .done(done),
        .generated_tokens(generated_tokens),
        .last_hidden_packet(last_hidden_packet)
    );

    assign packet_observed = ^last_hidden_packet;
    assign busy_observed = busy;

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    initial begin
        $dumpfile("build/tiny_autoregressive_serial_generated.vcd");
        $dumpvars(0, tb_tiny_autoregressive_serial_generated);
        reset = 1'b1;
        start = 1'b0;
        seed_token = {TOKEN_W}'d{vec["seed_token"]};
        expected_tokens = '0;
        errors = 0;
        cycles = 0;
{expected_assigns}
        repeat (2) @(posedge clk);
        @(negedge clk);
        reset = 1'b0;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        while (!done && cycles < 2000) begin
            @(posedge clk);
            cycles = cycles + 1;
        end
        if (!done) begin
            $display("FAIL timeout");
            errors = errors + 1;
        end
        $display("packet_observed=%0d busy_observed=%0d", packet_observed, busy_observed);
        $display("cycles=%0d", cycles);
        $display("generated_tokens=%0d,%0d,%0d,%0d",
            generated_tokens[0*TOKEN_W +: TOKEN_W],
            generated_tokens[1*TOKEN_W +: TOKEN_W],
            generated_tokens[2*TOKEN_W +: TOKEN_W],
            generated_tokens[3*TOKEN_W +: TOKEN_W]);
        for (int idx = 0; idx < STEPS; idx = idx + 1) begin
            if (generated_tokens[idx*TOKEN_W +: TOKEN_W] !== expected_tokens[idx*TOKEN_W +: TOKEN_W]) begin
                $display("FAIL step=%0d got=%0d expected=%0d", idx, generated_tokens[idx*TOKEN_W +: TOKEN_W], expected_tokens[idx*TOKEN_W +: TOKEN_W]);
                errors = errors + 1;
            end
        end
        if (errors != 0) begin
            $fatal;
        end
        $display("PASS");
        $finish;
    end
endmodule
"""


def render_serial_rom_wrapper(artifact: dict) -> str:
    base = render_serial_wrapper(artifact)
    replacements = [
        (
            """    function automatic int signed embedding_at(input int in_token, input int idx);
        begin
            embedding_at = ((in_token * 17 + idx * 29 + 7) % 129) - 64;
        end
    endfunction

    function automatic int signed weight_at(input int stage, input int row, input int col);
        begin
            weight_at = ((stage * 43 + row * 19 + col * 23 + 11) % 17) - 8;
        end
    endfunction

    function automatic int signed lm_head_at(input int out_token, input int idx);
        begin
            lm_head_at = ((out_token * 13 + idx * 7 + 5) % 15) - 7;
        end
    endfunction
""",
            f"""    logic signed [7:0] embedding_mem [0:VOCAB*DIM-1];
    logic signed [7:0] block0_weight_mem [0:DIM*DIM-1];
    logic signed [7:0] block1_weight_mem [0:DIM*DIM-1];
    logic signed [7:0] lm_head_weight_mem [0:VOCAB*DIM-1];

    initial begin
        $readmemh("{MEMORY_FILES['embedding']}", embedding_mem);
        $readmemh("{MEMORY_FILES['block0']}", block0_weight_mem);
        $readmemh("{MEMORY_FILES['block1']}", block1_weight_mem);
        $readmemh("{MEMORY_FILES['lm_head']}", lm_head_weight_mem);
    end

    function automatic int signed embedding_at(input int in_token, input int idx);
        begin
            embedding_at = int'(embedding_mem[in_token * DIM + idx]);
        end
    endfunction

    function automatic int signed weight_at(input int stage, input int row, input int col);
        begin
            if (stage == 0) begin
                weight_at = int'(block0_weight_mem[row * DIM + col]);
            end else begin
                weight_at = int'(block1_weight_mem[row * DIM + col]);
            end
        end
    endfunction

    function automatic int signed lm_head_at(input int out_token, input int idx);
        begin
            lm_head_at = int'(lm_head_weight_mem[out_token * DIM + idx]);
        end
    endfunction
""",
        ),
        ("module tiny_autoregressive_serial_generated", "module tiny_autoregressive_serial_rom_generated"),
    ]
    for old, new in replacements:
        base = base.replace(old, new)
    return base


def render_serial_rom_tb(artifact: dict) -> str:
    tb = render_serial_tb(artifact)
    return tb.replace("module tb_tiny_autoregressive_serial_generated", "module tb_tiny_autoregressive_serial_rom_generated").replace(
        "tiny_autoregressive_serial_generated dut",
        "tiny_autoregressive_serial_rom_generated dut",
    ).replace(
        '$dumpfile("build/tiny_autoregressive_serial_generated.vcd");',
        '$dumpfile("tiny_autoregressive_serial_rom_generated.vcd");',
    ).replace(
        "$dumpvars(0, tb_tiny_autoregressive_serial_generated);",
        "$dumpvars(0, tb_tiny_autoregressive_serial_rom_generated);",
    )


def write_mem(path: Path, values: list[int]) -> None:
    path.write_text("\n".join(hex_signed(value, 8) for value in values) + "\n")


def write_memory_files(out_dir: Path) -> None:
    write_mem(out_dir / MEMORY_FILES["embedding"], [embedding_value(token, idx) for token in range(VOCAB) for idx in range(DIM)])
    write_mem(out_dir / MEMORY_FILES["block0"], [weight_value(0, row, col) for row in range(DIM) for col in range(DIM)])
    write_mem(out_dir / MEMORY_FILES["block1"], [weight_value(1, row, col) for row in range(DIM) for col in range(DIM)])
    write_mem(out_dir / MEMORY_FILES["lm_head"], [lm_head_value(token, idx) for token in range(VOCAB) for idx in range(DIM)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-token", type=int, default=3)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out-dir", type=Path, default=Path("generated/tiny_autoregressive"))
    args = parser.parse_args()

    artifact = build_artifact(args.seed_token, args.steps)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tiny_autoregressive_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "tiny_autoregressive_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    write_memory_files(args.out_dir)
    (args.out_dir / "tiny_autoregressive_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_tiny_autoregressive_generated.sv").write_text(render_tb(artifact))
    (args.out_dir / "tiny_autoregressive_serial_generated.sv").write_text(render_serial_wrapper(artifact))
    (args.out_dir / "tb_tiny_autoregressive_serial_generated.sv").write_text(render_serial_tb(artifact))
    (args.out_dir / "tiny_autoregressive_serial_rom_generated.sv").write_text(render_serial_rom_wrapper(artifact))
    (args.out_dir / "tb_tiny_autoregressive_serial_rom_generated.sv").write_text(render_serial_rom_tb(artifact))
    print(f"wrote {args.out_dir}")
    print(f"seed={args.seed_token} generated={artifact['test_vectors'][0]['generated_tokens']}")
    print("partition=edge=e_block0_hidden_packet transport=hidden_state_packet")


if __name__ == "__main__":
    main()
