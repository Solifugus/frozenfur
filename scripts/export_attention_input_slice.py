#!/usr/bin/env python3
"""Export a RoPE/KV-cache/one-token attention-input RTL slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed, sv_int


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def build_artifact(
    qkv_dir: Path,
    plan_dir: Path,
    trace_dir: Path,
    attention_rows: int | None,
    attention_requant_multiplier: int,
    attention_requant_shift: int,
) -> dict:
    qkv_artifact = json.loads((qkv_dir / "qkv_slice_artifact.json").read_text())
    qkv_ir = json.loads((qkv_dir / "qkv_slice_ir.json").read_text())
    plan = json.loads((plan_dir / "block_graph_plan.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())

    require(qkv_ir["op"] == "qkv_slice", "unexpected QKV input IR")
    require(trace["execution"]["token_position"] == 0, "first attention-input slice expects token position 0")
    require(trace["execution"]["sequence_length"] == 1, "first attention-input slice expects one token")
    require(trace["execution"]["rope"] == "identity_at_position_0", "first RoPE RTL slice expects identity RoPE")
    require(trace["execution"]["attention"] == "single_token_grouped_attention", "unexpected attention trace mode")

    row_counts = qkv_artifact["slice"].get("projection_rows")
    if row_counts is None:
        rows = qkv_artifact["slice"]["rows_per_projection"]
        row_counts = {"q_proj": rows, "k_proj": rows, "v_proj": rows}
    q_rows = row_counts["q_proj"]
    k_rows = row_counts["k_proj"]
    v_rows = row_counts["v_proj"]
    head_dim = plan["model"]["head_dim"]
    attention_heads = plan["model"]["num_attention_heads"]
    require(q_rows % head_dim == 0, "q rows must be a multiple of head_dim")
    require(k_rows == v_rows, "k/v rows must match for this attention slice")
    require(k_rows % head_dim == 0, "k/v rows must be a multiple of head_dim")
    kv_heads = v_rows // head_dim
    require(kv_heads > 0, "at least one KV head is required")
    require(attention_heads % kv_heads == 0, "attention heads must be divisible by generated KV heads")
    if attention_rows is None:
        attention_rows = head_dim
    require(attention_rows > 0, "attention rows must be positive")
    require(attention_rows % head_dim == 0, "attention rows must be a multiple of head_dim")
    require(attention_rows <= attention_heads * head_dim, "attention rows exceed model hidden size")
    require(attention_requant_multiplier > 0, "attention requant multiplier must be positive")
    require(attention_requant_shift >= 0, "attention requant shift must be non-negative")

    vec = qkv_artifact["test_vectors"][0]
    q_rope = vec["q_expected"]
    k_cache = vec["k_expected"]
    v_cache = vec["v_expected"]
    heads_per_kv = attention_heads // kv_heads
    attention = []
    for idx in range(attention_rows):
        head_idx = idx // head_dim
        dim_idx = idx % head_dim
        kv_head_idx = head_idx // heads_per_kv
        raw_value = v_cache[kv_head_idx * head_dim + dim_idx]
        attention.append(requantize_signed(raw_value, attention_requant_multiplier, attention_requant_shift, 8))
    expected = q_rope + k_cache + v_cache + attention
    trace_attention = trace["checkpoints"]["attention"]["quantized"]["values"][:attention_rows]
    attention_delta = [actual - expected_item for actual, expected_item in zip(attention, trace_attention)]
    attention_abs = [abs(item) for item in attention_delta]

    return {
        "source": "smollm2_attention_input_slice",
        "source_plan": str(plan_dir / "block_graph_plan.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "source_qkv": str(qkv_dir / "qkv_slice_ir.json"),
        "nodes": ["attn_norm", "q_proj", "k_proj", "v_proj", "rope", "kv_cache", "attention"],
        "slice": {
            "in_dim": qkv_artifact["slice"]["in_dim"],
            "rows_per_projection": q_rows if q_rows == k_rows == v_rows else None,
            "projection_rows": row_counts,
            "head_dim": head_dim,
            "attention_heads": attention_heads,
            "kv_heads": kv_heads,
            "attention_rows": attention_rows,
            "output_dim": len(expected),
            "dimension_slice": True,
            "token_position": trace["execution"]["token_position"],
            "sequence_length": trace["execution"]["sequence_length"],
        },
        "placement": qkv_artifact["placement"],
        "numeric": {
            "input_width": qkv_artifact["numeric"]["input_width"],
            "output_width": qkv_artifact["numeric"]["qlinear_output_width"],
            "attention_requant_multiplier": attention_requant_multiplier,
            "attention_requant_shift": attention_requant_shift,
        },
        "contracts": {
            "rope": "identity_at_position_0",
            "kv_cache": {
                "kind": "single_token_write",
                "position": trace["execution"]["token_position"],
                "k_rows": k_rows,
                "v_rows": v_rows,
            },
            "attention": {
                "kind": "single_token_grouped_attention_value_repeat",
                "source": "v_cache",
                "heads": attention_heads,
                "generated_kv_heads": kv_heads,
                "head_dim": head_dim,
                "output_requantizer": {
                    "kind": "fixed_point_mul_shift_saturating_cast",
                    "multiplier": attention_requant_multiplier,
                    "shift": attention_requant_shift,
                },
            },
        },
        "trace_context": {
            "attention_checkpoint_q8_first": trace_attention,
            "attention_checkpoint_scale": trace["checkpoints"]["attention"]["quantized"]["scale"],
            "attention_expected_delta": attention_delta,
            "attention_max_abs_delta": max(attention_abs) if attention_abs else 0,
            "attention_mean_abs_delta": sum(attention_abs) / len(attention_abs) if attention_abs else 0.0,
            "attention_within_abs2": sum(1 for item in attention_abs if item <= 2),
            "attention_within_abs4": sum(1 for item in attention_abs if item <= 4),
        },
        "test_vectors": [
            {
                "input": vec["input"],
                "q_rope_expected": q_rope,
                "k_cache_expected": k_cache,
                "v_cache_expected": v_cache,
                "attention_expected": attention,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    return {
        "ir_version": 1,
        "op": "attention_input_slice",
        "name": "smollm2.block0.attention_input.slice",
        "source": {
            "plan": artifact["source_plan"],
            "trace": artifact["source_trace"],
            "qkv": artifact["source_qkv"],
            "nodes": artifact["nodes"],
        },
        "shape": {
            "input_dim": artifact["slice"]["in_dim"],
            "rows_per_projection": artifact["slice"]["rows_per_projection"],
            "projection_rows": artifact["slice"]["projection_rows"],
            "head_dim": artifact["slice"]["head_dim"],
            "attention_heads": artifact["slice"]["attention_heads"],
            "kv_heads": artifact["slice"]["kv_heads"],
            "attention_rows": artifact["slice"]["attention_rows"],
            "output_dim": artifact["slice"]["output_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["input_width"]},
            "output": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["output_width"]},
            "attention_output": {
                "dtype": "int",
                "signed": True,
                "bits": artifact["numeric"]["output_width"],
                "requant_multiplier": artifact["numeric"]["attention_requant_multiplier"],
                "shift": artifact["numeric"]["attention_requant_shift"],
            },
        },
        "schedule": {
            "kind": "qkv_then_rope_cache_single_token_attention",
            "nodes": [
                {"id": "qkv", "schedule": "serial_rmsnorm_bridge_then_serial_qkv"},
                {"id": "rope", "schedule": "identity_position_0"},
                {"id": "kv_cache", "schedule": "single_token_write"},
                {"id": "attention", "schedule": "single_token_v_repeat_requantized"},
            ],
        },
        "placement": artifact["placement"],
        "contracts": artifact["contracts"],
        "backend": {
            "qkv_wrapper": "qkv_slice_generated.sv",
            "wrapper": "attention_input_slice_generated.sv",
            "testbench": "tb_attention_input_slice_generated.sv",
        },
    }


def render_wrapper(artifact: dict) -> str:
    in_dim = artifact["slice"]["in_dim"]
    row_counts = artifact["slice"]["projection_rows"]
    q_rows = row_counts["q_proj"]
    k_rows = row_counts["k_proj"]
    v_rows = row_counts["v_proj"]
    head_dim = artifact["slice"]["head_dim"]
    attention_heads = artifact["slice"]["attention_heads"]
    kv_heads = artifact["slice"]["kv_heads"]
    heads_per_kv = attention_heads // kv_heads
    attention_rows = artifact["slice"]["attention_rows"]
    output_dim = artifact["slice"]["output_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["output_width"]
    position = artifact["slice"]["token_position"]
    attention_requant_multiplier = artifact["numeric"]["attention_requant_multiplier"]
    attention_requant_shift = artifact["numeric"]["attention_requant_shift"]
    attention_assigns = "\n".join(
        f"    assign output_vec[(OUT_ATTENTION_OFFSET + {idx})*OUT_W +: OUT_W] = requantize_attention($signed(v_cache_vec[{((idx // head_dim) // heads_per_kv) * head_dim + (idx % head_dim)}*OUT_W +: OUT_W]));"
        for idx in range(attention_rows)
    )
    return f"""`timescale 1ns/1ps

module attention_input_slice_generated #(
    parameter int IN_DIM = {in_dim},
    parameter int Q_ROWS = {q_rows},
    parameter int K_ROWS = {k_rows},
    parameter int V_ROWS = {v_rows},
    parameter int OUT_DIM = {output_dim},
    parameter int IN_W = {input_w},
    parameter int OUT_W = {output_w},
    parameter int QKV_OUT_DIM = Q_ROWS + K_ROWS + V_ROWS,
    parameter int POSITION_W = 16,
    parameter int ATTENTION_REQUANT_MUL = {attention_requant_multiplier},
    parameter int ATTENTION_REQUANT_SHIFT = {attention_requant_shift},
    parameter int ATTENTION_REQUANT_W = 24,
    parameter int QKV_Q_OFFSET = 0,
    parameter int QKV_K_OFFSET = Q_ROWS,
    parameter int QKV_V_OFFSET = Q_ROWS + K_ROWS,
    parameter int OUT_Q_ROPE_OFFSET = 0,
    parameter int OUT_K_CACHE_OFFSET = Q_ROWS,
    parameter int OUT_V_CACHE_OFFSET = Q_ROWS + K_ROWS,
    parameter int OUT_ATTENTION_OFFSET = Q_ROWS + K_ROWS + V_ROWS
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [IN_DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic kv_cache_write_valid,
    output logic [POSITION_W-1:0] kv_cache_position,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    logic qkv_start;
    logic qkv_busy;
    logic qkv_done;
    logic signed [QKV_OUT_DIM*OUT_W-1:0] qkv_output_vec;

    wire signed [Q_ROWS*OUT_W-1:0] q_rope_vec =
        qkv_output_vec[QKV_Q_OFFSET*OUT_W +: Q_ROWS*OUT_W];
    wire signed [K_ROWS*OUT_W-1:0] k_cache_vec =
        qkv_output_vec[QKV_K_OFFSET*OUT_W +: K_ROWS*OUT_W];
    wire signed [V_ROWS*OUT_W-1:0] v_cache_vec =
        qkv_output_vec[QKV_V_OFFSET*OUT_W +: V_ROWS*OUT_W];

    function automatic logic signed [OUT_W-1:0] requantize_attention(input logic signed [OUT_W-1:0] value);
        logic signed [ATTENTION_REQUANT_W-1:0] scaled;
        logic signed [ATTENTION_REQUANT_W-1:0] shifted;
        logic signed [ATTENTION_REQUANT_W-1:0] out_max;
        logic signed [ATTENTION_REQUANT_W-1:0] out_min;
        begin
            scaled = ATTENTION_REQUANT_W'(value) * ATTENTION_REQUANT_W'(ATTENTION_REQUANT_MUL);
            shifted = scaled >>> ATTENTION_REQUANT_SHIFT;
            out_max = ATTENTION_REQUANT_W'((1 << (OUT_W - 1)) - 1);
            out_min = -ATTENTION_REQUANT_W'(1 << (OUT_W - 1));
            if (shifted > out_max) begin
                requantize_attention = OUT_W'(out_max);
            end else if (shifted < out_min) begin
                requantize_attention = OUT_W'(out_min);
            end else begin
                requantize_attention = shifted[OUT_W-1:0];
            end
        end
    endfunction

    qkv_slice_generated #(
        .IN_DIM(IN_DIM),
        .Q_ROWS(Q_ROWS),
        .K_ROWS(K_ROWS),
        .V_ROWS(V_ROWS),
        .OUT_DIM(QKV_OUT_DIM),
        .IN_W(IN_W),
        .OUT_W(OUT_W)
    ) qkv (
        .clk(clk),
        .rst(rst),
        .start(qkv_start),
        .input_vec(input_vec),
        .busy(qkv_busy),
        .done(qkv_done),
        .output_vec(qkv_output_vec)
    );

    assign output_vec[OUT_Q_ROPE_OFFSET*OUT_W +: Q_ROWS*OUT_W] = q_rope_vec;
    assign output_vec[OUT_K_CACHE_OFFSET*OUT_W +: K_ROWS*OUT_W] = k_cache_vec;
    assign output_vec[OUT_V_CACHE_OFFSET*OUT_W +: V_ROWS*OUT_W] = v_cache_vec;
{attention_assigns}

    always_ff @(posedge clk) begin
        if (rst) begin
            qkv_start <= 1'b0;
            busy <= 1'b0;
            done <= 1'b0;
            kv_cache_write_valid <= 1'b0;
            kv_cache_position <= '0;
        end else begin
            qkv_start <= 1'b0;
            done <= 1'b0;
            kv_cache_write_valid <= 1'b0;
            kv_cache_position <= POSITION_W'({position});

            if (!busy && start) begin
                qkv_start <= 1'b1;
                busy <= 1'b1;
            end else if (busy && qkv_done) begin
                busy <= 1'b0;
                done <= 1'b1;
                kv_cache_write_valid <= 1'b1;
            end else begin
                busy <= busy | qkv_busy;
            end
        end
    end
endmodule
"""


def render_tb(artifact: dict) -> str:
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["output_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["output_width"]
    vec = artifact["test_vectors"][0]
    input_args = ", ".join(sv_int(value, input_w) for value in vec["input"])
    output_args = ", ".join(sv_int(value, output_w) for value in vec["expected"])
    input_task_args = ",\n".join(
        f"        input logic signed [{input_w - 1}:0] x{idx}" for idx in range(in_dim)
    )
    output_task_args = ",\n".join(
        f"        input logic signed [{output_w - 1}:0] y{idx}" for idx in range(out_dim)
    )
    input_assigns = "\n".join(
        f"            input_vec[{idx}*IN_W +: IN_W] = x{idx};" for idx in range(in_dim)
    )
    checks = " || ".join(f"out_at({idx}) !== y{idx}" for idx in range(out_dim))
    display_dim = min(out_dim, 32)
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    expected_values = ", ".join(f"y{idx}" for idx in range(out_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    expected_formats = ",".join(["%0d"] * out_dim)
    return f"""`timescale 1ns/1ps

module tb_attention_input_slice_generated;
    localparam int IN_DIM = {in_dim};
    localparam int OUT_DIM = {out_dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic kv_cache_write_valid;
    logic [15:0] kv_cache_position;
    logic signed [IN_DIM*IN_W-1:0] input_vec;
    logic signed [OUT_DIM*OUT_W-1:0] output_vec;

    attention_input_slice_generated dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
        .busy(busy),
        .done(done),
        .kv_cache_write_valid(kv_cache_write_valid),
        .kv_cache_position(kv_cache_position),
        .output_vec(output_vec)
    );

    initial clk = 1'b0;

    /* verilator lint_off BLKSEQ */
    always #5 clk = ~clk;
    /* verilator lint_on BLKSEQ */

    function automatic logic signed [OUT_W-1:0] out_at(input int idx);
        out_at = output_vec[idx*OUT_W +: OUT_W];
    endfunction

    task automatic run_case(
{input_task_args},
{output_task_args}
    );
        begin
{input_assigns}
            @(negedge clk);
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            wait (busy);
            wait (done);
            @(posedge clk);

            $display("output_first{display_dim}=({output_formats})", {output_values});
            if ({checks}) begin
                $display("FAIL expected=({expected_formats})", {expected_values});
                $fatal;
            end
            if (!kv_cache_write_valid || kv_cache_position != 16'd0) begin
                $display("FAIL kv_cache_write_valid=%0d kv_cache_position=%0d", kv_cache_write_valid, kv_cache_position);
                $fatal;
            end
        end
    endtask

    initial begin
        $dumpfile("build/attention_input_slice_generated.vcd");
        $dumpvars(0, tb_attention_input_slice_generated);
        input_vec = '0;
        repeat (2) @(negedge clk);
        rst = 1'b0;

        run_case({input_args}, {output_args});

        $display("PASS");
        $finish;
    end
endmodule
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qkv-dir", type=Path, default=Path("generated/smollm2_block_qkv"))
    parser.add_argument("--plan-dir", type=Path, default=Path("generated/smollm2_block_plan"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_attention_input"))
    parser.add_argument("--attention-rows", type=int)
    parser.add_argument("--attention-output-requant-multiplier", type=int, default=1)
    parser.add_argument("--attention-output-requant-shift", type=int, default=0)
    args = parser.parse_args()

    artifact = build_artifact(
        args.qkv_dir,
        args.plan_dir,
        args.trace_dir,
        args.attention_rows,
        args.attention_output_requant_multiplier,
        args.attention_output_requant_shift,
    )
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "attention_input_slice_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "attention_input_slice_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "attention_input_slice_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_attention_input_slice_generated.sv").write_text(render_tb(artifact))
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(f"slice={artifact['slice']['projection_rows']}, {artifact['slice']['attention_rows']} attention rows")
    print(f"expected_first24={artifact['test_vectors'][0]['expected'][:24]}")


if __name__ == "__main__":
    main()
