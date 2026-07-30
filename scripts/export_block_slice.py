#!/usr/bin/env python3
"""Export the first plan-driven transformer-block RTL slice."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from export_block_trace import TENSOR_NAMES, deterministic_hidden, load_tensor


def sv_int(value: int, width: int) -> str:
    if value < 0:
        return f"-{width}'sd{abs(value)}"
    return f"{width}'sd{value}"


def hex_signed(value: int, width: int) -> str:
    mask = (1 << width) - 1
    return f"{value & mask:0{max(1, math.ceil(width / 4))}x}"


def sat_signed(value: int, bits: int) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return max(lo, min(hi, value))


def quantize_symmetric_2d(values: list[list[float]], scale_values: list[list[float]] | None = None) -> tuple[list[list[int]], float]:
    source = scale_values if scale_values is not None else values
    max_abs = max(abs(value) for row in source for value in row)
    scale = max_abs / 127.0 if max_abs else 1.0
    quantized = []
    for row in values:
        quantized.append([sat_signed(int(round(value / scale)), 8) for value in row])
    return quantized, scale


def rms_power2_shift(values: list[int], eps: int) -> int:
    mean_square = (sum(value * value for value in values) // len(values)) + eps
    msb = 0
    for bit_idx in range(48):
        if mean_square & (1 << bit_idx):
            msb = bit_idx
    return (msb + 1) >> 1


def rmsnorm_reference(inputs: list[int], weights_q16: list[int], eps: int) -> list[int]:
    shift = rms_power2_shift(inputs, eps)
    return [sat_signed((xval * wval) >> shift, 16) for xval, wval in zip(inputs, weights_q16)]


def requantize_signed(value: int, multiplier: int, shift: int, bits: int) -> int:
    return sat_signed((value * multiplier) >> shift, bits)


def qlinear_reference(inputs: list[int], weights: list[list[int]], shift: int, multiplier: int = 1) -> list[int]:
    outputs = []
    for row in weights:
        acc = sum(xval * wval for xval, wval in zip(inputs, row))
        if multiplier == 1:
            outputs.append(sat_signed(acc >> shift, 8))
        else:
            outputs.append(requantize_signed(acc, multiplier, shift, 8))
    return outputs


def build_artifact(
    model_dir: Path,
    plan_dir: Path,
    trace_dir: Path,
    projection: str,
    in_dim: int,
    out_dim: int,
    weight_scale_rows: int,
    bridge_multiplier: int,
    bridge_shift: int,
    q_multiplier: int | None,
    q_shift_override: int | None,
    weight_storage: str,
    weight_mem_path: str | None = None,
) -> dict:
    plan = json.loads((plan_dir / "block_graph_plan.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    model = plan["model"]
    eps = 1
    full_input = in_dim == model["hidden_size"]
    if projection not in {"q_proj", "k_proj", "v_proj"}:
        raise SystemExit(f"Unsupported projection: {projection}")

    attn_weights = load_tensor(model_dir, TENSOR_NAMES["attn_norm"])[:in_dim]
    q_tensor = load_tensor(model_dir, TENSOR_NAMES[projection])
    if out_dim > q_tensor.shape[0]:
        raise SystemExit(f"{projection} has only {q_tensor.shape[0]} rows, requested {out_dim}")
    q_weights_full = q_tensor[:out_dim, :in_dim]
    q_weight_scale_source = q_tensor[:min(weight_scale_rows, q_tensor.shape[0]), :in_dim]
    q_weights, q_weight_scale = quantize_symmetric_2d(q_weights_full.tolist(), q_weight_scale_source.tolist())
    rms_weights = [int(round(float(value) * 256.0)) for value in attn_weights.tolist()]
    hidden_input = [int(round(value * 128.0)) for value in deterministic_hidden(model["hidden_size"])[:in_dim].tolist()]
    rms_expected = rmsnorm_reference(hidden_input, rms_weights, eps)
    bridge_expected = [requantize_signed(value, bridge_multiplier, bridge_shift, 8) for value in rms_expected]
    q_shift = q_shift_override if q_shift_override is not None else max(0, math.ceil(math.log2(max(1, in_dim))))
    q_requant_multiplier = q_multiplier if q_multiplier is not None else 1
    expected = qlinear_reference(bridge_expected, q_weights, q_shift, q_requant_multiplier)
    q_trace = trace["checkpoints"][projection]["quantized"]["values"][:out_dim]
    q_trace_delta = [expected_value - trace_value for expected_value, trace_value in zip(expected, q_trace)]
    trace_tolerance = trace["tolerance_contract"]["activation_q8_abs"]

    return {
        "source": "smollm2_block_slice",
        "model_dir": str(model_dir),
        "source_plan": str(plan_dir / "block_graph_plan.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "nodes": ["attn_norm", projection],
        "projection": projection,
        "slice": {
            "in_dim": in_dim,
            "out_dim": out_dim,
            "input_offset": 0,
            "output_offset": 0,
            "weight_scale_rows": weight_scale_rows,
            "dimension_slice": True,
            "full_input_rows": full_input,
            "note": (
                f"This computes full-width {projection} rows, but only for a slice of output rows."
                if full_input
                else f"This is a tiny RTL smoke slice, not the full 576-wide {projection} accumulation."
            ),
        },
        "placement": {
            "device": "chip0",
            "block": "block0_attention",
            "partition_kind": "layer_block",
        },
        "numeric": {
            "input_width": 8,
            "rms_weight_width": 16,
            "rms_output_width": 16,
            "qlinear_input_width": 8,
            "qlinear_weight_width": 8,
            "qlinear_output_width": 8,
            "qlinear_acc_width": 32,
            "rms_weight_scale": 1.0 / 256.0,
            "qlinear_weight_scale": q_weight_scale,
            "bridge_multiplier": bridge_multiplier,
            "bridge_shift": bridge_shift,
            "qlinear_requant_multiplier": q_requant_multiplier,
            "qlinear_shift": q_shift,
            "rms_eps": eps,
            "qlinear_weight_storage": weight_storage,
            "qlinear_weight_mem_path": weight_mem_path,
        },
        "weights": {
            "attn_norm_q16": rms_weights,
            "q_proj_q8": q_weights,
            "projection_q8": q_weights,
        },
        "trace_context": {
            "attn_norm_checkpoint_q8_first": trace["checkpoints"]["attn_norm"]["quantized"]["values"][:in_dim],
            "projection_checkpoint": projection,
            "projection_checkpoint_q8_first": q_trace,
            "projection_checkpoint_scale": trace["checkpoints"][projection]["quantized"]["scale"],
            "projection_expected_delta": q_trace_delta,
            "q_proj_activation_tolerance": trace_tolerance,
            "projection_within_trace_tolerance": all(abs(delta) <= trace_tolerance for delta in q_trace_delta),
            "q_proj_checkpoint_q8_first": q_trace if projection == "q_proj" else [],
            "q_proj_checkpoint_scale": trace["checkpoints"][projection]["quantized"]["scale"] if projection == "q_proj" else None,
            "q_proj_expected_delta": q_trace_delta if projection == "q_proj" else [],
            "q_proj_within_trace_tolerance": (
                all(abs(delta) <= trace_tolerance for delta in q_trace_delta)
                if projection == "q_proj"
                else False
            ),
        },
        "test_vectors": [
            {
                "input": hidden_input,
                "rmsnorm_expected": rms_expected,
                "bridge_expected": bridge_expected,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    projection = artifact["projection"]
    return {
        "ir_version": 1,
        "op": "block_slice",
        "name": f"smollm2.block0.attn_norm_{projection}.slice",
        "source": {
            "plan": artifact["source_plan"],
            "trace": artifact["source_trace"],
            "nodes": artifact["nodes"],
        },
        "shape": {
            "input_dim": artifact["slice"]["in_dim"],
            "output_dim": artifact["slice"]["out_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": numeric["input_width"]},
            "rms_weight": {"dtype": "int", "signed": True, "bits": numeric["rms_weight_width"], "scale": numeric["rms_weight_scale"]},
            "rms_output": {"dtype": "int", "signed": True, "bits": numeric["rms_output_width"]},
            "bridge": {
                "dtype": "int",
                "signed": True,
                "bits": numeric["qlinear_input_width"],
                "cast": "fixed_point_mul_shift_saturating_cast",
                "multiplier": numeric["bridge_multiplier"],
                "shift": numeric["bridge_shift"],
            },
            "qlinear_weight": {"dtype": "int", "signed": True, "bits": numeric["qlinear_weight_width"], "scale": numeric["qlinear_weight_scale"]},
            "qlinear_accumulator": {"dtype": "int", "signed": True, "bits": numeric["qlinear_acc_width"]},
            "output": {
                "dtype": "int",
                "signed": True,
                "bits": numeric["qlinear_output_width"],
                "requant_multiplier": numeric["qlinear_requant_multiplier"],
                "shift": numeric["qlinear_shift"],
            },
        },
        "schedule": {
            "kind": "serial_rmsnorm_then_single_mac_qlinear",
            "nodes": [
                {"id": "attn_norm", "schedule": "serial"},
                {"id": projection, "schedule": "single_mac_serial"},
            ],
        },
        "placement": artifact["placement"],
        "backend": {
            "rms_engine": "rtl/rmsnorm_serial_engine.sv",
            "qlinear_engine": (
                "rtl/qlinear_sync_engine.sv"
                if numeric["qlinear_weight_storage"] in {"synchronous_rom", "readmemh_sync"}
                else "rtl/qlinear_engine.sv"
            ),
            "wrapper": "block_slice_generated.sv",
            "testbench": "tb_block_slice_generated.sv",
            "qlinear_weight_storage": numeric["qlinear_weight_storage"],
        },
        "verification": {
            "reference": "block_slice_artifact.json:test_vectors",
            "source_trace_checkpoint": projection,
            "dimension_slice": artifact["slice"]["dimension_slice"],
        },
    }


def render_wrapper(ir: dict, artifact: dict) -> str:
    shape = ir["shape"]
    numeric = artifact["numeric"]
    row_addr_w = 1 if shape["output_dim"] <= 2 else math.ceil(math.log2(shape["output_dim"]))
    col_addr_w = 1 if shape["input_dim"] <= 2 else math.ceil(math.log2(shape["input_dim"]))
    case_w = row_addr_w + col_addr_w
    hex_digits = max(1, math.ceil(case_w / 4))
    rms_weight_assigns = "\n".join(
        f"    assign rms_weight_vec[{idx}*RMS_WEIGHT_W +: RMS_WEIGHT_W] = {sv_int(value, numeric['rms_weight_width'])};"
        for idx, value in enumerate(artifact["weights"]["attn_norm_q16"])
    )
    q_weight_cases = []
    q_weight_values = []
    for row_idx, row in enumerate(artifact["weights"]["q_proj_q8"]):
        for col_idx, value in enumerate(row):
            key = (row_idx << col_addr_w) | col_idx
            q_weight_cases.append(f"            {case_w}'h{key:0{hex_digits}x}: q_weight_value = {sv_int(value, 8)};")
            q_weight_values.append(value)
    q_weight_array = ", ".join(sv_int(value, 8) for value in q_weight_values)
    if numeric["qlinear_weight_storage"] == "case":
        q_weight_rom = f"""    always_comb begin
        case ({{q_weight_row, q_weight_col}})
{chr(10).join(q_weight_cases)}
            default: q_weight_value = 8'sd0;
        endcase
    end
"""
    elif numeric["qlinear_weight_storage"] in {"memory_array", "synchronous_rom", "readmemh_sync"}:
        q_weight_inits = "\n".join(
            f"        q_weight_rom[{idx}] = {sv_int(value, 8)};"
            for idx, value in enumerate(q_weight_values)
        )
        if numeric["qlinear_weight_storage"] == "readmemh_sync":
            if not numeric["qlinear_weight_mem_path"]:
                raise SystemExit("readmemh_sync requires qlinear_weight_mem_path")
            q_weight_init = f"""    initial begin
        $readmemh("{numeric["qlinear_weight_mem_path"]}", q_weight_rom);
    end
"""
        else:
            q_weight_init = f"""    initial begin
{q_weight_inits}
    end
"""
        q_weight_read = (
            "    always_ff @(posedge clk) begin\n"
            "        q_weight_value <= q_weight_rom[int'(q_weight_row) * IN_DIM + int'(q_weight_col)];\n"
            "    end\n"
            if numeric["qlinear_weight_storage"] in {"synchronous_rom", "readmemh_sync"}
            else "    always_comb begin\n"
            "        q_weight_value = q_weight_rom[int'(q_weight_row) * IN_DIM + int'(q_weight_col)];\n"
            "    end\n"
        )
        q_weight_rom = f"""    localparam int Q_WEIGHT_COUNT = OUT_DIM * IN_DIM;
    logic signed [Q_WEIGHT_W-1:0] q_weight_rom [0:Q_WEIGHT_COUNT-1];

{q_weight_init}
{q_weight_read}
"""
    else:
        raise SystemExit(f"Unsupported qlinear weight storage: {numeric['qlinear_weight_storage']}")
    return f"""`timescale 1ns/1ps

module block_slice_generated #(
    parameter int IN_DIM = {shape["input_dim"]},
    parameter int OUT_DIM = {shape["output_dim"]},
    parameter int IN_W = {numeric["input_width"]},
    parameter int RMS_WEIGHT_W = {numeric["rms_weight_width"]},
    parameter int RMS_OUT_W = {numeric["rms_output_width"]},
    parameter int Q_IN_W = {numeric["qlinear_input_width"]},
    parameter int Q_WEIGHT_W = {numeric["qlinear_weight_width"]},
    parameter int Q_ACC_W = {numeric["qlinear_acc_width"]},
    parameter int OUT_W = {numeric["qlinear_output_width"]},
    parameter int BRIDGE_MUL = {numeric["bridge_multiplier"]},
    parameter int BRIDGE_SHIFT = {numeric["bridge_shift"]},
    parameter int Q_REQUANT_MUL = {numeric["qlinear_requant_multiplier"]},
    parameter int Q_SHIFT = {numeric["qlinear_shift"]},
    parameter int RMS_EPS = {numeric["rms_eps"]},
    parameter int BRIDGE_IDX_W = (IN_DIM <= 2) ? 1 : $clog2(IN_DIM),
    parameter int ROW_ADDR_W = {row_addr_w},
    parameter int COL_ADDR_W = {col_addr_w}
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [IN_DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    typedef enum logic [1:0] {{
        ST_IDLE,
        ST_RMS,
        ST_BRIDGE,
        ST_LINEAR
    }} state_t;

    state_t state;
    logic rms_start;
    logic rms_busy;
    logic rms_done;
    logic q_start;
    logic q_busy;
    logic q_done;
    logic [BRIDGE_IDX_W-1:0] bridge_idx;
    logic signed [IN_DIM*RMS_WEIGHT_W-1:0] rms_weight_vec;
    logic signed [IN_DIM*RMS_OUT_W-1:0] rms_output_vec;
    logic signed [IN_DIM*Q_IN_W-1:0] q_input_vec;
    logic [ROW_ADDR_W-1:0] q_weight_row;
    logic [COL_ADDR_W-1:0] q_weight_col;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [ROW_ADDR_W-1:0] q_bias_row;
    /* verilator lint_on UNUSEDSIGNAL */
    logic signed [Q_WEIGHT_W-1:0] q_weight_value;
    logic signed [Q_ACC_W-1:0] q_bias_value;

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

{q_weight_rom}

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

    {"qlinear_sync_engine" if numeric["qlinear_weight_storage"] in {"synchronous_rom", "readmemh_sync"} else "qlinear_engine"} #(
        .IN_DIM(IN_DIM),
        .OUT_DIM(OUT_DIM),
        .IN_W(Q_IN_W),
        .W_W(Q_WEIGHT_W),
        .ACC_W(Q_ACC_W),
        .OUT_W(OUT_W),
        .SHIFT(Q_SHIFT),
        .REQUANT_MUL(Q_REQUANT_MUL),
        .ROW_ADDR_W(ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)
    ) q_proj (
        .clk(clk),
        .rst(rst),
        .start(q_start),
        .input_vec(q_input_vec),
        .weight_value(q_weight_value),
        .bias_value(q_bias_value),
        .weight_row(q_weight_row),
        .weight_col(q_weight_col),
        .bias_row(q_bias_row),
        .busy(q_busy),
        .done(q_done),
        .output_vec(output_vec)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            rms_start <= 1'b0;
            q_start <= 1'b0;
        end else begin
            done <= 1'b0;
            rms_start <= 1'b0;
            q_start <= 1'b0;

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
                        q_start <= 1'b1;
                        state <= ST_LINEAR;
                    end else begin
                        bridge_idx <= bridge_idx + 1'b1;
                    end
                end

                ST_LINEAR: begin
                    busy <= 1'b1 | q_busy;
                    if (q_done) begin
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


def render_tb(ir: dict, artifact: dict) -> str:
    shape = ir["shape"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["qlinear_output_width"]
    vec = artifact["test_vectors"][0]
    input_args = ", ".join(sv_int(value, input_w) for value in vec["input"])
    output_args = ", ".join(sv_int(value, output_w) for value in vec["expected"])
    input_task_args = ",\n".join(
        f"        input logic signed [{input_w - 1}:0] x{idx}" for idx in range(shape["input_dim"])
    )
    output_task_args = ",\n".join(
        f"        input logic signed [{output_w - 1}:0] y{idx}" for idx in range(shape["output_dim"])
    )
    input_assigns = "\n".join(
        f"            input_vec[{idx}*IN_W +: IN_W] = x{idx};" for idx in range(shape["input_dim"])
    )
    checks = " || ".join(f"out_at({idx}) !== y{idx}" for idx in range(shape["output_dim"]))
    output_values = ", ".join(f"out_at({idx})" for idx in range(shape["output_dim"]))
    expected_values = ", ".join(f"y{idx}" for idx in range(shape["output_dim"]))
    formats = ",".join(["%0d"] * shape["output_dim"])
    return f"""`timescale 1ns/1ps

module tb_block_slice_generated;
    localparam int IN_DIM = {shape["input_dim"]};
    localparam int OUT_DIM = {shape["output_dim"]};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic signed [IN_DIM*IN_W-1:0] input_vec;
    logic signed [OUT_DIM*OUT_W-1:0] output_vec;

    block_slice_generated dut (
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
        $dumpfile("build/block_slice_generated.vcd");
        $dumpvars(0, tb_block_slice_generated);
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
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--plan-dir", type=Path, default=Path("generated/smollm2_block_plan"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_slice"))
    parser.add_argument("--projection", choices=["q_proj", "k_proj", "v_proj"], default="q_proj")
    parser.add_argument("--in-dim", type=int, default=4)
    parser.add_argument("--out-dim", type=int, default=3)
    parser.add_argument("--weight-scale-rows", type=int)
    parser.add_argument("--bridge-multiplier", type=int, default=1)
    parser.add_argument("--bridge-shift", type=int, default=0)
    parser.add_argument("--qlinear-requant-multiplier", type=int)
    parser.add_argument("--qlinear-shift", type=int)
    parser.add_argument("--weight-storage", choices=["case", "memory_array", "synchronous_rom", "readmemh_sync"], default="case")
    args = parser.parse_args()

    artifact = build_artifact(
        args.model_dir,
        args.plan_dir,
        args.trace_dir,
        args.projection,
        args.in_dim,
        args.out_dim,
        args.weight_scale_rows if args.weight_scale_rows is not None else args.out_dim,
        args.bridge_multiplier,
        args.bridge_shift,
        args.qlinear_requant_multiplier,
        args.qlinear_shift,
        args.weight_storage,
        str(args.out_dir / f"{args.projection}_weights.mem") if args.weight_storage == "readmemh_sync" else None,
    )
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "block_slice_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "block_slice_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    if args.weight_storage == "readmemh_sync":
        mem_values = [
            hex_signed(value, artifact["numeric"]["qlinear_weight_width"])
            for row in artifact["weights"]["q_proj_q8"]
            for value in row
        ]
        (args.out_dir / f"{args.projection}_weights.mem").write_text("\n".join(mem_values) + "\n")
    (args.out_dir / "block_slice_generated.sv").write_text(render_wrapper(ir, artifact))
    (args.out_dir / "tb_block_slice_generated.sv").write_text(render_tb(ir, artifact))
    vec = artifact["test_vectors"][0]
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(f"slice={artifact['slice']['out_dim']}x{artifact['slice']['in_dim']}")
    print(f"expected={vec['expected']}")


if __name__ == "__main__":
    main()
