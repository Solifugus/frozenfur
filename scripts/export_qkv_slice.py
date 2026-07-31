#!/usr/bin/env python3
"""Export a shared-attn_norm QKV projection RTL slice."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from export_block_slice import build_artifact, hex_signed, sv_int


PROJECTIONS = {
    "q_proj": {"requant_mul": 311, "requant_shift": 17},
    "k_proj": {"requant_mul": 275, "requant_shift": 17},
    "v_proj": {"requant_mul": 677, "requant_shift": 18},
}


def projection_rows(rows: int, q_rows: int | None, k_rows: int | None, v_rows: int | None) -> dict[str, int]:
    return {
        "q_proj": q_rows if q_rows is not None else rows,
        "k_proj": k_rows if k_rows is not None else rows,
        "v_proj": v_rows if v_rows is not None else rows,
    }


def build_qkv_artifact(
    model_dir: Path,
    plan_dir: Path,
    trace_dir: Path,
    out_dir: Path,
    rows: int,
    q_rows: int | None,
    k_rows: int | None,
    v_rows: int | None,
) -> dict:
    projection_artifacts = {}
    row_counts = projection_rows(rows, q_rows, k_rows, v_rows)
    for projection, settings in PROJECTIONS.items():
        out_rows = row_counts[projection]
        projection_artifacts[projection] = build_artifact(
            model_dir=model_dir,
            plan_dir=plan_dir,
            trace_dir=trace_dir,
            projection=projection,
            in_dim=576,
            out_dim=out_rows,
            weight_scale_rows=out_rows,
            bridge_multiplier=2,
            bridge_shift=0,
            q_multiplier=settings["requant_mul"],
            q_shift_override=settings["requant_shift"],
            weight_storage="readmemh_sync",
            weight_mem_path=str(out_dir / f"{projection}_weights.mem"),
        )

    q_artifact = projection_artifacts["q_proj"]
    expected = []
    for projection in PROJECTIONS:
        expected.extend(projection_artifacts[projection]["test_vectors"][0]["expected"])

    return {
        "source": "smollm2_qkv_slice",
        "model_dir": str(model_dir),
        "source_plan": q_artifact["source_plan"],
        "source_trace": q_artifact["source_trace"],
        "nodes": ["attn_norm", "q_proj", "k_proj", "v_proj"],
        "slice": {
            "in_dim": q_artifact["slice"]["in_dim"],
            "rows_per_projection": rows if len(set(row_counts.values())) == 1 else None,
            "projection_rows": row_counts,
            "output_dim": sum(row_counts.values()),
            "dimension_slice": True,
            "full_input_rows": True,
        },
        "placement": q_artifact["placement"],
        "numeric": {
            "input_width": q_artifact["numeric"]["input_width"],
            "rms_weight_width": q_artifact["numeric"]["rms_weight_width"],
            "rms_output_width": q_artifact["numeric"]["rms_output_width"],
            "qlinear_input_width": q_artifact["numeric"]["qlinear_input_width"],
            "qlinear_weight_width": q_artifact["numeric"]["qlinear_weight_width"],
            "qlinear_output_width": q_artifact["numeric"]["qlinear_output_width"],
            "qlinear_acc_width": q_artifact["numeric"]["qlinear_acc_width"],
            "rms_weight_scale": q_artifact["numeric"]["rms_weight_scale"],
            "bridge_multiplier": 2,
            "bridge_shift": 0,
            "rms_eps": q_artifact["numeric"]["rms_eps"],
            "projections": {
                projection: {
                    "qlinear_weight_scale": artifact["numeric"]["qlinear_weight_scale"],
                    "qlinear_requant_multiplier": artifact["numeric"]["qlinear_requant_multiplier"],
                    "qlinear_shift": artifact["numeric"]["qlinear_shift"],
                    "weight_mem_path": artifact["numeric"]["qlinear_weight_mem_path"],
                }
                for projection, artifact in projection_artifacts.items()
            },
        },
        "weights": {
            "attn_norm_q16": q_artifact["weights"]["attn_norm_q16"],
            **{
                projection: artifact["weights"]["projection_q8"]
                for projection, artifact in projection_artifacts.items()
            },
        },
        "test_vectors": [
            {
                "input": q_artifact["test_vectors"][0]["input"],
                "rmsnorm_expected": q_artifact["test_vectors"][0]["rmsnorm_expected"],
                "bridge_expected": q_artifact["test_vectors"][0]["bridge_expected"],
                "q_expected": projection_artifacts["q_proj"]["test_vectors"][0]["expected"],
                "k_expected": projection_artifacts["k_proj"]["test_vectors"][0]["expected"],
                "v_expected": projection_artifacts["v_proj"]["test_vectors"][0]["expected"],
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    return {
        "ir_version": 1,
        "op": "qkv_slice",
        "name": "smollm2.block0.attn_norm_qkv.slice",
        "source": {
            "plan": artifact["source_plan"],
            "trace": artifact["source_trace"],
            "nodes": artifact["nodes"],
        },
        "shape": {
            "input_dim": artifact["slice"]["in_dim"],
            "rows_per_projection": artifact["slice"]["rows_per_projection"],
            "projection_rows": artifact["slice"]["projection_rows"],
            "output_dim": artifact["slice"]["output_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": numeric["input_width"]},
            "rms_weight": {"dtype": "int", "signed": True, "bits": numeric["rms_weight_width"], "scale": numeric["rms_weight_scale"]},
            "bridge": {
                "dtype": "int",
                "signed": True,
                "bits": numeric["qlinear_input_width"],
                "cast": "fixed_point_mul_shift_saturating_cast",
                "multiplier": numeric["bridge_multiplier"],
                "shift": numeric["bridge_shift"],
            },
            "projections": numeric["projections"],
        },
        "schedule": {
            "kind": "serial_rmsnorm_bridge_then_serial_qkv",
            "nodes": [
                {"id": "attn_norm", "schedule": "serial"},
                {"id": "bridge", "schedule": "serial"},
                {"id": "q_proj", "schedule": "single_mac_serial"},
                {"id": "k_proj", "schedule": "single_mac_serial"},
                {"id": "v_proj", "schedule": "single_mac_serial"},
            ],
        },
        "placement": artifact["placement"],
        "backend": {
            "rms_engine": "rtl/rmsnorm_serial_engine.sv",
            "qlinear_engine": "rtl/qlinear_sync_engine.sv",
            "wrapper": "qkv_slice_generated.sv",
            "testbench": "tb_qkv_slice_generated.sv",
            "qlinear_weight_storage": "readmemh_sync",
        },
    }


def render_rom(prefix: str, artifact: dict) -> str:
    numeric = artifact["numeric"]
    weights = artifact["weights"][prefix]
    values = [value for row in weights for value in row]
    mem_path = numeric["projections"][prefix]["weight_mem_path"]
    upper = prefix.split("_")[0].upper()
    return f"""    localparam int {upper}_WEIGHT_COUNT = {upper}_ROWS * IN_DIM;
    logic signed [Q_WEIGHT_W-1:0] {prefix}_weight_rom [0:{upper}_WEIGHT_COUNT-1];

    initial begin
        $readmemh("{mem_path}", {prefix}_weight_rom);
    end

    always_ff @(posedge clk) begin
        {prefix}_weight_value <= {prefix}_weight_rom[int'({prefix}_weight_row) * IN_DIM + int'({prefix}_weight_col)];
    end
"""


def render_wrapper(artifact: dict) -> str:
    numeric = artifact["numeric"]
    row_counts = artifact["slice"]["projection_rows"]
    q_rows = row_counts["q_proj"]
    k_rows = row_counts["k_proj"]
    v_rows = row_counts["v_proj"]
    in_dim = artifact["slice"]["in_dim"]
    total_out = artifact["slice"]["output_dim"]
    q_row_addr_w = 1 if q_rows <= 2 else math.ceil(math.log2(q_rows))
    k_row_addr_w = 1 if k_rows <= 2 else math.ceil(math.log2(k_rows))
    v_row_addr_w = 1 if v_rows <= 2 else math.ceil(math.log2(v_rows))
    col_addr_w = 1 if in_dim <= 2 else math.ceil(math.log2(in_dim))
    rms_weight_assigns = "\n".join(
        f"    assign rms_weight_vec[{idx}*RMS_WEIGHT_W +: RMS_WEIGHT_W] = {sv_int(value, numeric['rms_weight_width'])};"
        for idx, value in enumerate(artifact["weights"]["attn_norm_q16"])
    )
    roms = "\n".join(render_rom(projection, artifact) for projection in PROJECTIONS)
    instances = []
    for projection, settings in numeric["projections"].items():
        prefix = projection
        upper = projection.split("_")[0].upper()
        instances.append(
            f"""    qlinear_sync_engine #(
        .IN_DIM(IN_DIM),
        .OUT_DIM({upper}_ROWS),
        .IN_W(Q_IN_W),
        .W_W(Q_WEIGHT_W),
        .ACC_W(Q_ACC_W),
        .OUT_W(OUT_W),
        .SHIFT({settings["qlinear_shift"]}),
        .REQUANT_MUL({settings["qlinear_requant_multiplier"]}),
        .ROW_ADDR_W({upper}_ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)
    ) {projection} (
        .clk(clk),
        .rst(rst),
        .start({prefix}_start),
        .input_vec(q_input_vec),
        .weight_value({prefix}_weight_value),
        .bias_value(q_bias_value),
        .weight_row({prefix}_weight_row),
        .weight_col({prefix}_weight_col),
        .bias_row({prefix}_bias_row),
        .busy({prefix}_busy),
        .done({prefix}_done),
        .output_vec({prefix}_output_vec)
    );

    assign output_vec[{upper}_OUT_OFFSET*OUT_W +: {upper}_ROWS*OUT_W] = {prefix}_output_vec;
"""
        )

    return f"""`timescale 1ns/1ps

module qkv_slice_generated #(
    parameter int IN_DIM = {in_dim},
    parameter int Q_ROWS = {q_rows},
    parameter int K_ROWS = {k_rows},
    parameter int V_ROWS = {v_rows},
    parameter int OUT_DIM = {total_out},
    parameter int IN_W = {numeric["input_width"]},
    parameter int RMS_WEIGHT_W = {numeric["rms_weight_width"]},
    parameter int RMS_OUT_W = {numeric["rms_output_width"]},
    parameter int Q_IN_W = {numeric["qlinear_input_width"]},
    parameter int Q_WEIGHT_W = {numeric["qlinear_weight_width"]},
    parameter int Q_ACC_W = {numeric["qlinear_acc_width"]},
    parameter int OUT_W = {numeric["qlinear_output_width"]},
    parameter int BRIDGE_MUL = {numeric["bridge_multiplier"]},
    parameter int BRIDGE_SHIFT = {numeric["bridge_shift"]},
    parameter int RMS_EPS = {numeric["rms_eps"]},
    parameter int BRIDGE_IDX_W = (IN_DIM <= 2) ? 1 : $clog2(IN_DIM),
    parameter int Q_ROW_ADDR_W = {q_row_addr_w},
    parameter int K_ROW_ADDR_W = {k_row_addr_w},
    parameter int V_ROW_ADDR_W = {v_row_addr_w},
    parameter int COL_ADDR_W = {col_addr_w},
    parameter int Q_OUT_OFFSET = 0,
    parameter int K_OUT_OFFSET = Q_ROWS,
    parameter int V_OUT_OFFSET = Q_ROWS + K_ROWS
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [IN_DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    typedef enum logic [2:0] {{
        ST_IDLE,
        ST_RMS,
        ST_BRIDGE,
        ST_Q,
        ST_K,
        ST_V
    }} state_t;

    state_t state;
    logic rms_start;
    logic rms_busy;
    logic rms_done;
    logic [BRIDGE_IDX_W-1:0] bridge_idx;
    logic signed [IN_DIM*RMS_WEIGHT_W-1:0] rms_weight_vec;
    logic signed [IN_DIM*RMS_OUT_W-1:0] rms_output_vec;
    logic signed [IN_DIM*Q_IN_W-1:0] q_input_vec;
    logic signed [Q_ACC_W-1:0] q_bias_value;

    logic q_proj_start, k_proj_start, v_proj_start;
    logic q_proj_busy, k_proj_busy, v_proj_busy;
    logic q_proj_done, k_proj_done, v_proj_done;
    logic [Q_ROW_ADDR_W-1:0] q_proj_weight_row;
    logic [K_ROW_ADDR_W-1:0] k_proj_weight_row;
    logic [V_ROW_ADDR_W-1:0] v_proj_weight_row;
    logic [COL_ADDR_W-1:0] q_proj_weight_col, k_proj_weight_col, v_proj_weight_col;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [Q_ROW_ADDR_W-1:0] q_proj_bias_row;
    logic [K_ROW_ADDR_W-1:0] k_proj_bias_row;
    logic [V_ROW_ADDR_W-1:0] v_proj_bias_row;
    /* verilator lint_on UNUSEDSIGNAL */
    logic signed [Q_WEIGHT_W-1:0] q_proj_weight_value, k_proj_weight_value, v_proj_weight_value;
    logic signed [Q_ROWS*OUT_W-1:0] q_proj_output_vec;
    logic signed [K_ROWS*OUT_W-1:0] k_proj_output_vec;
    logic signed [V_ROWS*OUT_W-1:0] v_proj_output_vec;

{rms_weight_assigns}

    function automatic logic signed [Q_IN_W-1:0] sat_to_q8(input logic signed [RMS_OUT_W-1:0] value);
        localparam int BRIDGE_W = RMS_OUT_W + 16;
        logic signed [BRIDGE_W-1:0] scaled;
        logic signed [RMS_OUT_W-1:0] shifted;
        logic signed [RMS_OUT_W-1:0] out_max;
        logic signed [RMS_OUT_W-1:0] out_min;
        begin
            scaled = value * BRIDGE_W'(BRIDGE_MUL);
            shifted = RMS_OUT_W'(scaled >>> BRIDGE_SHIFT);
            out_max = {{{{(RMS_OUT_W-Q_IN_W+1){{1'b0}}}}, {{(Q_IN_W-1){{1'b1}}}}}};
            out_min = {{{{(RMS_OUT_W-Q_IN_W+1){{1'b1}}}}, {{(Q_IN_W-1){{1'b0}}}}}};
            if (shifted > out_max) begin
                sat_to_q8 = {{1'b0, {{(Q_IN_W-1){{1'b1}}}}}};
            end else if (shifted < out_min) begin
                sat_to_q8 = {{1'b1, {{(Q_IN_W-1){{1'b0}}}}}};
            end else begin
                sat_to_q8 = shifted[Q_IN_W-1:0];
            end
        end
    endfunction

{roms}

    assign q_bias_value = '0;

    rmsnorm_serial_engine #(
        .DIM(IN_DIM),
        .IN_W(IN_W),
        .WEIGHT_W(RMS_WEIGHT_W),
        .OUT_W(RMS_OUT_W),
        .ACC_W(48),
        .EPS(RMS_EPS)
    ) attn_norm (
        .clk(clk),
        .rst(rst),
        .start(rms_start),
        .input_vec(input_vec),
        .weight_vec(rms_weight_vec),
        .busy(rms_busy),
        .done(rms_done),
        .output_vec(rms_output_vec)
    );

{chr(10).join(instances)}

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            rms_start <= 1'b0;
            q_proj_start <= 1'b0;
            k_proj_start <= 1'b0;
            v_proj_start <= 1'b0;
            bridge_idx <= '0;
        end else begin
            done <= 1'b0;
            rms_start <= 1'b0;
            q_proj_start <= 1'b0;
            k_proj_start <= 1'b0;
            v_proj_start <= 1'b0;

            case (state)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        rms_start <= 1'b1;
                        bridge_idx <= '0;
                        state <= ST_RMS;
                    end
                end

                ST_RMS: begin
                    busy <= 1'b1 | rms_busy;
                    if (rms_done) begin
                        bridge_idx <= '0;
                        state <= ST_BRIDGE;
                    end
                end

                ST_BRIDGE: begin
                    busy <= 1'b1;
                    q_input_vec[bridge_idx*Q_IN_W +: Q_IN_W] <=
                        sat_to_q8(rms_output_vec[bridge_idx*RMS_OUT_W +: RMS_OUT_W]);
                    if (int'(bridge_idx) == IN_DIM - 1) begin
                        q_proj_start <= 1'b1;
                        state <= ST_Q;
                    end else begin
                        bridge_idx <= bridge_idx + 1'b1;
                    end
                end

                ST_Q: begin
                    busy <= 1'b1 | q_proj_busy;
                    if (q_proj_done) begin
                        k_proj_start <= 1'b1;
                        state <= ST_K;
                    end
                end

                ST_K: begin
                    busy <= 1'b1 | k_proj_busy;
                    if (k_proj_done) begin
                        v_proj_start <= 1'b1;
                        state <= ST_V;
                    end
                end

                ST_V: begin
                    busy <= 1'b1 | v_proj_busy;
                    if (v_proj_done) begin
                        busy <= 1'b0;
                        done <= 1'b1;
                        state <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end
endmodule
"""


def render_tb(artifact: dict) -> str:
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["output_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["qlinear_output_width"]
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
    output_values = ", ".join(f"out_at({idx})" for idx in range(out_dim))
    expected_values = ", ".join(f"y{idx}" for idx in range(out_dim))
    formats = ",".join(["%0d"] * out_dim)
    return f"""`timescale 1ns/1ps

module tb_qkv_slice_generated;
    localparam int IN_DIM = {in_dim};
    localparam int OUT_DIM = {out_dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic signed [IN_DIM*IN_W-1:0] input_vec;
    logic signed [OUT_DIM*OUT_W-1:0] output_vec;

    qkv_slice_generated dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
        .busy(busy),
        .done(done),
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

            $display("output=({formats})", {output_values});
            if ({checks}) begin
                $display("FAIL expected=({formats})", {expected_values});
                $fatal;
            end
        end
    endtask

    initial begin
        $dumpfile("build/qkv_slice_generated.vcd");
        $dumpvars(0, tb_qkv_slice_generated);
        input_vec = '0;
        repeat (2) @(negedge clk);
        rst = 1'b0;

        run_case({input_args}, {output_args});

        $display("PASS");
        $finish;
    end
endmodule
"""


def write_mem_files(out_dir: Path, artifact: dict) -> None:
    width = artifact["numeric"]["qlinear_weight_width"]
    for projection in PROJECTIONS:
        values = [
            hex_signed(value, width)
            for row in artifact["weights"][projection]
            for value in row
        ]
        (out_dir / f"{projection}_weights.mem").write_text("\n".join(values) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--plan-dir", type=Path, default=Path("generated/smollm2_block_plan"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_qkv"))
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--q-rows", type=int)
    parser.add_argument("--k-rows", type=int)
    parser.add_argument("--v-rows", type=int)
    args = parser.parse_args()

    artifact = build_qkv_artifact(
        args.model_dir,
        args.plan_dir,
        args.trace_dir,
        args.out_dir,
        args.rows,
        args.q_rows,
        args.k_rows,
        args.v_rows,
    )
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "qkv_slice_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "qkv_slice_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    write_mem_files(args.out_dir, artifact)
    (args.out_dir / "qkv_slice_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_qkv_slice_generated.sv").write_text(render_tb(artifact))
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(f"slice={artifact['slice']['projection_rows']}")
    print(f"expected_first24={artifact['test_vectors'][0]['expected'][:24]}")


if __name__ == "__main__":
    main()
