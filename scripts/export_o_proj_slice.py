#!/usr/bin/env python3
"""Export the first o_proj RTL slice fed by calibrated attention output."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from export_block_slice import hex_signed, quantize_symmetric_2d, requantize_signed, sv_int
from export_block_trace import TENSOR_NAMES, load_tensor


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def qlinear_accumulators(inputs: list[int], weights: list[list[int]]) -> list[int]:
    return [sum(xval * wval for xval, wval in zip(inputs, row)) for row in weights]


def stats(outputs: list[int], target: list[int], tolerance: int) -> dict:
    deltas = [out - ref for out, ref in zip(outputs, target)]
    abs_deltas = [abs(delta) for delta in deltas]
    return {
        "mean_abs_error": sum(abs_deltas) / len(abs_deltas),
        "max_abs_error": max(abs_deltas),
        "within_tolerance": sum(delta <= tolerance for delta in abs_deltas),
        "count": len(outputs),
        "outputs_first16": outputs[:16],
        "target_first16": target[:16],
        "deltas_first16": deltas[:16],
    }


def best_requantizer(accumulators: list[int], target: list[int], tolerance: int) -> dict:
    candidates = []
    for shift in range(24):
        for multiplier in range(1, 4096):
            outputs = [requantize_signed(value, multiplier, shift, 8) for value in accumulators]
            candidates.append(
                {
                    "kind": "fixed_point_mul_shift_saturating_cast",
                    "multiplier": multiplier,
                    "shift": shift,
                    **stats(outputs, target, tolerance),
                }
            )
    candidates.sort(key=lambda item: (item["mean_abs_error"], item["max_abs_error"], -item["within_tolerance"], item["shift"], item["multiplier"]))
    return candidates[0]


def build_artifact(
    model_dir: Path,
    attention_dir: Path,
    trace_dir: Path,
    rows: int,
    out_dir: Path,
    per_row_calibration: Path | None,
) -> dict:
    attention_artifact = json.loads((attention_dir / "attention_input_slice_artifact.json").read_text())
    attention_ir = json.loads((attention_dir / "attention_input_slice_ir.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())

    require(attention_ir["op"] == "attention_input_slice", "unexpected attention input IR")
    require(attention_artifact["slice"]["attention_rows"] == 576, "o_proj expects full hidden-size attention input")
    require(rows > 0, "row count must be positive")
    require(rows <= 576, "row count exceeds o_proj output dim")

    vec = attention_artifact["test_vectors"][0]
    attention_input = vec["attention_expected"]
    weights_full = load_tensor(model_dir, TENSOR_NAMES["o_proj"])[:rows, : len(attention_input)]
    weights_q8, weight_scale = quantize_symmetric_2d(weights_full.tolist())
    accumulators = qlinear_accumulators(attention_input, weights_q8)
    target = trace["checkpoints"]["o_proj"]["quantized"]["values"][:rows]
    tolerance = trace["tolerance_contract"]["activation_q8_abs"]
    requantizer = best_requantizer(accumulators, target, tolerance)
    per_row_requantizers = None
    if per_row_calibration is not None:
        report = json.loads((per_row_calibration / "o_proj_calibration.json").read_text())
        require(report["shape"]["output_dim"] == rows, "per-row calibration row count mismatch")
        per_row_requantizers = report["per_row_requantizers"]
        require(len(per_row_requantizers) == rows, "per-row requantizer length mismatch")
        expected = [
            requantize_signed(value, per_row_requantizers[row]["multiplier"], per_row_requantizers[row]["shift"], 8)
            for row, value in enumerate(accumulators)
        ]
        requantization_kind = "per_row_fixed_point_mul_shift"
    else:
        expected = requantizer["outputs_first16"] + [
            requantize_signed(value, requantizer["multiplier"], requantizer["shift"], 8)
            for value in accumulators[16:]
        ]
        requantization_kind = "global_fixed_point_mul_shift"
    output_stats = stats(expected, target, tolerance)

    return {
        "source": "smollm2_o_proj_slice",
        "model_dir": str(model_dir),
        "source_attention": str(attention_dir / "attention_input_slice_ir.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "nodes": ["attention", "o_proj"],
        "slice": {
            "in_dim": len(attention_input),
            "out_dim": rows,
            "input_offset": 0,
            "output_offset": 0,
            "dimension_slice": True,
        },
        "placement": {
            "device": "chip0",
            "block": "block0_attention",
            "partition_kind": "layer_block",
        },
        "numeric": {
            "input_width": 8,
            "qlinear_weight_width": 8,
            "qlinear_output_width": 8,
            "qlinear_acc_width": 32,
            "qlinear_weight_scale": weight_scale,
            "qlinear_requant_multiplier": requantizer["multiplier"],
            "qlinear_shift": requantizer["shift"],
            "qlinear_requantization": requantization_kind,
            "qlinear_weight_mem_path": str(out_dir / "o_proj_weights.mem"),
        },
        "weights": {
            "o_proj_q8": weights_q8,
        },
        "requantization": {
            "kind": requantization_kind,
            "global": requantizer,
            "per_row": per_row_requantizers,
        },
        "trace_context": {
            "o_proj_checkpoint_q8_first": target,
            "o_proj_checkpoint_scale": trace["checkpoints"]["o_proj"]["quantized"]["scale"],
            "o_proj_expected_delta": output_stats["deltas_first16"] + [out - ref for out, ref in zip(expected[16:], target[16:])],
            "o_proj_max_abs_delta": output_stats["max_abs_error"],
            "o_proj_mean_abs_delta": output_stats["mean_abs_error"],
            "o_proj_within_abs2": output_stats["within_tolerance"],
            "o_proj_tolerance": tolerance,
        },
        "calibration": {
            "requantizer": requantizer,
            "per_row_source": str(per_row_calibration / "o_proj_calibration.json") if per_row_calibration is not None else None,
        },
        "test_vectors": [
            {
                "input": attention_input,
                "accumulators": accumulators,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    return {
        "ir_version": 1,
        "op": "o_proj_slice",
        "name": "smollm2.block0.o_proj.slice",
        "source": {
            "attention": artifact["source_attention"],
            "trace": artifact["source_trace"],
            "nodes": artifact["nodes"],
        },
        "shape": {
            "input_dim": artifact["slice"]["in_dim"],
            "output_dim": artifact["slice"]["out_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": numeric["input_width"]},
            "qlinear_weight": {"dtype": "int", "signed": True, "bits": numeric["qlinear_weight_width"], "scale": numeric["qlinear_weight_scale"]},
            "qlinear_accumulator": {"dtype": "int", "signed": True, "bits": numeric["qlinear_acc_width"]},
            "output": {
                "dtype": "int",
                "signed": True,
                "bits": numeric["qlinear_output_width"],
                "requant_multiplier": numeric["qlinear_requant_multiplier"],
                "shift": numeric["qlinear_shift"],
                "requantization": numeric["qlinear_requantization"],
            },
        },
        "schedule": {
            "kind": "single_mac_serial_o_proj",
            "nodes": [{"id": "o_proj", "schedule": "single_mac_serial"}],
        },
        "placement": artifact["placement"],
        "backend": {
            "qlinear_engine": (
                "rtl/qlinear_sync_engine_row_requant.sv"
                if numeric["qlinear_requantization"] == "per_row_fixed_point_mul_shift"
                else "rtl/qlinear_sync_engine.sv"
            ),
            "wrapper": "o_proj_slice_generated.sv",
            "testbench": "tb_o_proj_slice_generated.sv",
            "qlinear_weight_storage": "readmemh_sync",
        },
    }


def render_requant_case(name: str, rows: list[dict], field: str, width: int) -> str:
    cases = "\n".join(
        f"            {row['row']}: {name} = {width}'sd{row[field]};"
        if field == "multiplier"
        else f"            {row['row']}: {name} = {width}'d{row[field]};"
        for row in rows
    )
    default = f"{width}'sd1" if field == "multiplier" else f"{width}'d0"
    signed = "signed " if field == "multiplier" else ""
    return f"""    function automatic logic {signed}[{width - 1}:0] {name}(input int row);
        begin
            case (row)
{cases}
            default: {name} = {default};
            endcase
        end
    endfunction
"""


def render_wrapper(artifact: dict) -> str:
    numeric = artifact["numeric"]
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["out_dim"]
    row_addr_w = 1 if out_dim <= 2 else math.ceil(math.log2(out_dim))
    col_addr_w = 1 if in_dim <= 2 else math.ceil(math.log2(in_dim))
    per_row = artifact["requantization"]["per_row"]
    if per_row is not None:
        requant_helpers = (
            render_requant_case("requant_mul_at", per_row, "multiplier", 16)
            + "\n"
            + render_requant_case("requant_shift_at", per_row, "shift", 6)
        )
        requant_decls = """    logic [ROW_ADDR_W-1:0] requant_row;
    logic signed [15:0] requant_mul_value;
    logic [5:0] requant_shift_value;
"""
        requant_assigns = """    assign requant_mul_value = requant_mul_at(int'(requant_row));
    assign requant_shift_value = requant_shift_at(int'(requant_row));
"""
        global_requant_unused = """    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] unused_global_requant_params = SHIFT + REQUANT_MUL;
    /* verilator lint_on UNUSEDSIGNAL */
"""
        engine_rtl = "qlinear_sync_engine_row_requant"
        engine_params = """        .IN_DIM(IN_DIM),
        .OUT_DIM(OUT_DIM),
        .IN_W(IN_W),
        .W_W(W_W),
        .ACC_W(ACC_W),
        .OUT_W(OUT_W),
        .REQUANT_MUL_W(16),
        .SHIFT_W(6),
        .ROW_ADDR_W(ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)"""
        engine_ports = """        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
        .weight_value(weight_value),
        .bias_value(bias_value),
        .requant_mul_value(requant_mul_value),
        .requant_shift_value(requant_shift_value),
        .weight_row(weight_row),
        .weight_col(weight_col),
        .bias_row(bias_row),
        .requant_row(requant_row),
        .busy(busy),
        .done(done),
        .output_vec(output_vec)"""
    else:
        requant_helpers = ""
        requant_decls = ""
        requant_assigns = ""
        global_requant_unused = ""
        engine_rtl = "qlinear_sync_engine"
        engine_params = """        .IN_DIM(IN_DIM),
        .OUT_DIM(OUT_DIM),
        .IN_W(IN_W),
        .W_W(W_W),
        .ACC_W(ACC_W),
        .OUT_W(OUT_W),
        .SHIFT(SHIFT),
        .REQUANT_MUL(REQUANT_MUL),
        .ROW_ADDR_W(ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)"""
        engine_ports = """        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
        .weight_value(weight_value),
        .bias_value(bias_value),
        .weight_row(weight_row),
        .weight_col(weight_col),
        .bias_row(bias_row),
        .busy(busy),
        .done(done),
        .output_vec(output_vec)"""
    return f"""`timescale 1ns/1ps

module o_proj_slice_generated #(
    parameter int IN_DIM = {in_dim},
    parameter int OUT_DIM = {out_dim},
    parameter int IN_W = {numeric["input_width"]},
    parameter int W_W = {numeric["qlinear_weight_width"]},
    parameter int ACC_W = {numeric["qlinear_acc_width"]},
    parameter int OUT_W = {numeric["qlinear_output_width"]},
    parameter int SHIFT = {numeric["qlinear_shift"]},
    parameter int REQUANT_MUL = {numeric["qlinear_requant_multiplier"]},
    parameter int ROW_ADDR_W = {row_addr_w},
    parameter int COL_ADDR_W = {col_addr_w},
    parameter int WEIGHT_COUNT = IN_DIM * OUT_DIM
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [IN_DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    logic signed [W_W-1:0] weight_rom [0:WEIGHT_COUNT-1];
    logic signed [W_W-1:0] weight_value;
    logic signed [ACC_W-1:0] bias_value;
    logic [ROW_ADDR_W-1:0] weight_row;
    logic [COL_ADDR_W-1:0] weight_col;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [ROW_ADDR_W-1:0] bias_row;
    /* verilator lint_on UNUSEDSIGNAL */
{requant_decls}

    initial begin
        $readmemh("{numeric["qlinear_weight_mem_path"]}", weight_rom);
    end

    always_ff @(posedge clk) begin
        weight_value <= weight_rom[int'(weight_row) * IN_DIM + int'(weight_col)];
    end

    assign bias_value = '0;
{requant_assigns}
{global_requant_unused}
{requant_helpers}

    {engine_rtl} #(
{engine_params}
    ) o_proj (
{engine_ports}
    );
endmodule
"""


def render_tb(artifact: dict) -> str:
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["out_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["qlinear_output_width"]
    vec = artifact["test_vectors"][0]
    input_args = ", ".join(sv_int(value, input_w) for value in vec["input"])
    output_args = ", ".join(sv_int(value, output_w) for value in vec["expected"])
    input_task_args = ",\n".join(f"        input logic signed [{input_w - 1}:0] x{idx}" for idx in range(in_dim))
    output_task_args = ",\n".join(f"        input logic signed [{output_w - 1}:0] y{idx}" for idx in range(out_dim))
    input_assigns = "\n".join(f"            input_vec[{idx}*IN_W +: IN_W] = x{idx};" for idx in range(in_dim))
    checks = " || ".join(f"out_at({idx}) !== y{idx}" for idx in range(out_dim))
    display_dim = min(out_dim, 32)
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    expected_values = ", ".join(f"y{idx}" for idx in range(out_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    expected_formats = ",".join(["%0d"] * out_dim)
    return f"""`timescale 1ns/1ps

module tb_o_proj_slice_generated;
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

    o_proj_slice_generated dut (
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

            $display("output_first{display_dim}=({output_formats})", {output_values});
            if ({checks}) begin
                $display("FAIL expected=({expected_formats})", {expected_values});
                $fatal;
            end
        end
    endtask

    initial begin
        $dumpfile("build/o_proj_slice_generated.vcd");
        $dumpvars(0, tb_o_proj_slice_generated);
        input_vec = '0;
        repeat (2) @(negedge clk);
        rst = 1'b0;

        run_case({input_args}, {output_args});

        $display("PASS");
        $finish;
    end
endmodule
"""


def write_mem_file(out_dir: Path, artifact: dict) -> None:
    width = artifact["numeric"]["qlinear_weight_width"]
    values = [hex_signed(value, width) for row in artifact["weights"]["o_proj_q8"] for value in row]
    (out_dir / "o_proj_weights.mem").write_text("\n".join(values) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--attention-dir", type=Path, default=Path("generated/smollm2_block_attention_kvfull"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_o_proj"))
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--per-row-calibration", type=Path)
    args = parser.parse_args()

    artifact = build_artifact(args.model_dir, args.attention_dir, args.trace_dir, args.rows, args.out_dir, args.per_row_calibration)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "o_proj_slice_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "o_proj_slice_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    write_mem_file(args.out_dir, artifact)
    (args.out_dir / "o_proj_slice_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_o_proj_slice_generated.sv").write_text(render_tb(artifact))
    stats_text = artifact["trace_context"]
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(f"rows={artifact['slice']['out_dim']}")
    print(
        "trace="
        f"mae={stats_text['o_proj_mean_abs_delta']:.6g} "
        f"max={stats_text['o_proj_max_abs_delta']} "
        f"within={stats_text['o_proj_within_abs2']}/{artifact['slice']['out_dim']}"
    )


if __name__ == "__main__":
    main()
