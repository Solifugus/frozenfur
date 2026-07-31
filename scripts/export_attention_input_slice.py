#!/usr/bin/env python3
"""Export a RoPE/KV-cache/one-token attention-input RTL slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import sv_int


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def build_artifact(qkv_dir: Path, plan_dir: Path, trace_dir: Path, attention_rows: int | None) -> dict:
    qkv_artifact = json.loads((qkv_dir / "qkv_slice_artifact.json").read_text())
    qkv_ir = json.loads((qkv_dir / "qkv_slice_ir.json").read_text())
    plan = json.loads((plan_dir / "block_graph_plan.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())

    require(qkv_ir["op"] == "qkv_slice", "unexpected QKV input IR")
    require(trace["execution"]["token_position"] == 0, "first attention-input slice expects token position 0")
    require(trace["execution"]["sequence_length"] == 1, "first attention-input slice expects one token")
    require(trace["execution"]["rope"] == "identity_at_position_0", "first RoPE RTL slice expects identity RoPE")
    require(trace["execution"]["attention"] == "single_token_grouped_attention", "unexpected attention trace mode")

    rows = qkv_artifact["slice"]["rows_per_projection"]
    require(rows == plan["model"]["head_dim"], "first attention slice expects one head_dim row group")
    if attention_rows is None:
        attention_rows = rows
    require(attention_rows > 0, "attention rows must be positive")
    require(attention_rows % rows == 0, "attention rows must be a multiple of the value head slice")

    vec = qkv_artifact["test_vectors"][0]
    q_rope = vec["q_expected"]
    k_cache = vec["k_expected"]
    v_cache = vec["v_expected"]
    attention = [v_cache[idx % rows] for idx in range(attention_rows)]
    expected = q_rope + k_cache + v_cache + attention

    return {
        "source": "smollm2_attention_input_slice",
        "source_plan": str(plan_dir / "block_graph_plan.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "source_qkv": str(qkv_dir / "qkv_slice_ir.json"),
        "nodes": ["attn_norm", "q_proj", "k_proj", "v_proj", "rope", "kv_cache", "attention"],
        "slice": {
            "in_dim": qkv_artifact["slice"]["in_dim"],
            "rows_per_projection": rows,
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
        },
        "contracts": {
            "rope": "identity_at_position_0",
            "kv_cache": {
                "kind": "single_token_write",
                "position": trace["execution"]["token_position"],
                "k_rows": rows,
                "v_rows": rows,
            },
            "attention": {
                "kind": "single_token_grouped_attention_value_repeat",
                "source": "v_cache",
                "heads": attention_rows // rows,
                "head_dim": rows,
            },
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
            "attention_rows": artifact["slice"]["attention_rows"],
            "output_dim": artifact["slice"]["output_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["input_width"]},
            "output": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["output_width"]},
        },
        "schedule": {
            "kind": "qkv_then_rope_cache_single_token_attention",
            "nodes": [
                {"id": "qkv", "schedule": "serial_rmsnorm_bridge_then_serial_qkv"},
                {"id": "rope", "schedule": "identity_position_0"},
                {"id": "kv_cache", "schedule": "single_token_write"},
                {"id": "attention", "schedule": "single_token_v_repeat"},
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
    rows = artifact["slice"]["rows_per_projection"]
    attention_rows = artifact["slice"]["attention_rows"]
    output_dim = artifact["slice"]["output_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["output_width"]
    position = artifact["slice"]["token_position"]
    attention_assigns = "\n".join(
        f"    assign output_vec[(OUT_ATTENTION_OFFSET + {idx})*OUT_W +: OUT_W] = v_cache_vec[{idx % rows}*OUT_W +: OUT_W];"
        for idx in range(attention_rows)
    )
    return f"""`timescale 1ns/1ps

module attention_input_slice_generated #(
    parameter int IN_DIM = {in_dim},
    parameter int ROWS_PER_PROJ = {rows},
    parameter int OUT_DIM = {output_dim},
    parameter int IN_W = {input_w},
    parameter int OUT_W = {output_w},
    parameter int QKV_OUT_DIM = ROWS_PER_PROJ * 3,
    parameter int POSITION_W = 16,
    parameter int QKV_Q_OFFSET = 0,
    parameter int QKV_K_OFFSET = ROWS_PER_PROJ,
    parameter int QKV_V_OFFSET = ROWS_PER_PROJ * 2,
    parameter int OUT_Q_ROPE_OFFSET = 0,
    parameter int OUT_K_CACHE_OFFSET = ROWS_PER_PROJ,
    parameter int OUT_V_CACHE_OFFSET = ROWS_PER_PROJ * 2,
    parameter int OUT_ATTENTION_OFFSET = ROWS_PER_PROJ * 3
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

    wire signed [ROWS_PER_PROJ*OUT_W-1:0] q_rope_vec =
        qkv_output_vec[QKV_Q_OFFSET*OUT_W +: ROWS_PER_PROJ*OUT_W];
    wire signed [ROWS_PER_PROJ*OUT_W-1:0] k_cache_vec =
        qkv_output_vec[QKV_K_OFFSET*OUT_W +: ROWS_PER_PROJ*OUT_W];
    wire signed [ROWS_PER_PROJ*OUT_W-1:0] v_cache_vec =
        qkv_output_vec[QKV_V_OFFSET*OUT_W +: ROWS_PER_PROJ*OUT_W];

    qkv_slice_generated #(
        .IN_DIM(IN_DIM),
        .ROWS_PER_PROJ(ROWS_PER_PROJ),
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

    assign output_vec[OUT_Q_ROPE_OFFSET*OUT_W +: ROWS_PER_PROJ*OUT_W] = q_rope_vec;
    assign output_vec[OUT_K_CACHE_OFFSET*OUT_W +: ROWS_PER_PROJ*OUT_W] = k_cache_vec;
    assign output_vec[OUT_V_CACHE_OFFSET*OUT_W +: ROWS_PER_PROJ*OUT_W] = v_cache_vec;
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
    args = parser.parse_args()

    artifact = build_artifact(args.qkv_dir, args.plan_dir, args.trace_dir, args.attention_rows)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "attention_input_slice_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "attention_input_slice_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "attention_input_slice_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_attention_input_slice_generated.sv").write_text(render_tb(artifact))
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(f"slice={artifact['slice']['rows_per_projection']} qkv rows, {artifact['slice']['attention_rows']} attention rows")
    print(f"expected_first24={artifact['test_vectors'][0]['expected'][:24]}")


if __name__ == "__main__":
    main()
