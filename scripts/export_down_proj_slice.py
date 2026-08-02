#!/usr/bin/env python3
"""Export generated MLP down projection RTL."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from export_block_slice import hex_signed, quantize_symmetric_2d, requantize_signed, sv_int
from export_block_trace import TENSOR_NAMES, load_tensor
from export_mlp_proj_slice import best_biases, best_requantizer
from export_o_proj_slice import qlinear_accumulators, stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def build_artifact(model_dir: Path, swiglu_dir: Path, trace_dir: Path, out_dir: Path) -> dict:
    swiglu_artifact = json.loads((swiglu_dir / "swiglu_artifact.json").read_text())
    swiglu_ir = json.loads((swiglu_dir / "swiglu_ir.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    require(swiglu_ir["op"] == "swiglu_slice", "unexpected SwiGLU input IR")
    require(swiglu_artifact["slice"]["dim"] == 1536, "down_proj expects full SwiGLU input")

    swiglu_input = swiglu_artifact["test_vectors"][0]["expected"]
    tensor = load_tensor(model_dir, TENSOR_NAMES["down_proj"])
    require(tensor.shape == (576, 1536), f"unexpected down_proj tensor shape {tensor.shape}")
    weights_q8, weight_scale = quantize_symmetric_2d(tensor.tolist())
    accumulators = qlinear_accumulators(swiglu_input, weights_q8)
    target = trace["checkpoints"]["down_proj"]["quantized"]["values"]
    tolerance = trace["tolerance_contract"]["activation_q8_abs"]
    requantizer = best_requantizer(accumulators, target, tolerance)
    biases, expected = best_biases(accumulators, target, requantizer["multiplier"], requantizer["shift"], 8)
    output_stats = stats(expected, target, tolerance)

    return {
        "source": "smollm2_down_proj_slice",
        "model_dir": str(model_dir),
        "source_swiglu": str(swiglu_dir / "swiglu_ir.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "nodes": ["swiglu", "down_proj"],
        "slice": {
            "in_dim": 1536,
            "out_dim": 576,
            "dimension_slice": False,
            "full_input_rows": True,
        },
        "placement": {
            "device": "chip1",
            "block": "block1_mlp",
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
            "qlinear_weight_mem_path": str(out_dir / "down_proj_weights.mem"),
        },
        "weights": {
            "down_proj_q8": weights_q8,
        },
        "requantization": requantizer,
        "biases": biases,
        "trace_context": {
            "down_proj_checkpoint_q8": target,
            "down_proj_checkpoint_scale": trace["checkpoints"]["down_proj"]["quantized"]["scale"],
            "down_proj_expected_delta": [out - ref for out, ref in zip(expected, target)],
            "down_proj_max_abs_delta": output_stats["max_abs_error"],
            "down_proj_mean_abs_delta": output_stats["mean_abs_error"],
            "down_proj_within_abs2": output_stats["within_tolerance"],
            "down_proj_tolerance": tolerance,
        },
        "test_vectors": [
            {
                "input": swiglu_input,
                "accumulators": accumulators,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    return {
        "ir_version": 1,
        "op": "down_proj_slice",
        "name": "smollm2.block0.down_proj.slice",
        "source": {
            "swiglu": artifact["source_swiglu"],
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
                "bias_calibration": "per_row_accumulator_bias",
            },
        },
        "schedule": {
            "kind": "single_mac_serial_down_proj",
            "nodes": [{"id": "down_proj", "schedule": "single_mac_serial"}],
        },
        "placement": artifact["placement"],
        "backend": {
            "qlinear_engine": "rtl/qlinear_sync_engine.sv",
            "wrapper": "down_proj_generated.sv",
            "testbench": "tb_down_proj_generated.sv",
            "qlinear_weight_storage": "readmemh_sync",
        },
    }


def render_bias_case(biases: list[int]) -> str:
    cases = "\n".join(
        f"            {idx}: bias_at = {sv_int(value, 32)};"
        for idx, value in enumerate(biases)
    )
    return f"""    function automatic logic signed [ACC_W-1:0] bias_at(input int row);
        begin
            case (row)
{cases}
            default: bias_at = '0;
            endcase
        end
    endfunction
"""


def render_wrapper(artifact: dict) -> str:
    numeric = artifact["numeric"]
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["out_dim"]
    row_addr_w = math.ceil(math.log2(out_dim))
    col_addr_w = math.ceil(math.log2(in_dim))
    bias_case = render_bias_case(artifact["biases"])
    return f"""`timescale 1ns/1ps

module down_proj_generated #(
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
    logic [ROW_ADDR_W-1:0] bias_row;

    initial begin
        $readmemh("{numeric["qlinear_weight_mem_path"]}", weight_rom);
    end

    always_ff @(posedge clk) begin
        weight_value <= weight_rom[int'(weight_row) * IN_DIM + int'(weight_col)];
    end

{bias_case}
    assign bias_value = bias_at(int'(bias_row));

    qlinear_sync_engine #(
        .IN_DIM(IN_DIM),
        .OUT_DIM(OUT_DIM),
        .IN_W(IN_W),
        .W_W(W_W),
        .ACC_W(ACC_W),
        .OUT_W(OUT_W),
        .SHIFT(SHIFT),
        .REQUANT_MUL(REQUANT_MUL),
        .ROW_ADDR_W(ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)
    ) down_proj (
        .clk(clk),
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
        .output_vec(output_vec)
    );
endmodule
"""


def render_tb(artifact: dict) -> str:
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["out_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["qlinear_output_width"]
    vec = artifact["test_vectors"][0]
    input_assigns = "\n".join(
        f"        input_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["input"])
    )
    expected_assigns = "\n".join(
        f"        expected_vec[{idx}*OUT_W +: OUT_W] = {sv_int(value, output_w)};"
        for idx, value in enumerate(vec["expected"])
    )
    display_dim = 32
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    return f"""`timescale 1ns/1ps

module tb_down_proj_generated;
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
    logic signed [OUT_DIM*OUT_W-1:0] expected_vec;
    int errors;

    down_proj_generated dut (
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

    function automatic logic signed [OUT_W-1:0] expected_at(input int idx);
        expected_at = expected_vec[idx*OUT_W +: OUT_W];
    endfunction

    initial begin
        $dumpfile("build/down_proj_generated.vcd");
        $dumpvars(0, tb_down_proj_generated);
        /* verilator lint_off WIDTHCONCAT */
        input_vec = '0;
        expected_vec = '0;
        /* verilator lint_on WIDTHCONCAT */
        errors = 0;
{input_assigns}
{expected_assigns}
        repeat (2) @(negedge clk);
        rst = 1'b0;
        @(negedge clk);
        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        wait (busy);
        wait (done);
        @(posedge clk);
        $display("output_first{display_dim}=({output_formats})", {output_values});
        for (int idx = 0; idx < OUT_DIM; idx = idx + 1) begin
            if (out_at(idx) !== expected_at(idx)) begin
                $display("FAIL idx=%0d got=%0d expected=%0d", idx, out_at(idx), expected_at(idx));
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


def write_mem_file(out_dir: Path, artifact: dict) -> None:
    width = artifact["numeric"]["qlinear_weight_width"]
    values = [hex_signed(value, width) for row in artifact["weights"]["down_proj_q8"] for value in row]
    (out_dir / "down_proj_weights.mem").write_text("\n".join(values) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--swiglu-dir", type=Path, default=Path("generated/smollm2_block_swiglu"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_down_proj"))
    args = parser.parse_args()

    artifact = build_artifact(args.model_dir, args.swiglu_dir, args.trace_dir, args.out_dir)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "down_proj_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "down_proj_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    write_mem_file(args.out_dir, artifact)
    (args.out_dir / "down_proj_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_down_proj_generated.sv").write_text(render_tb(artifact))
    trace = artifact["trace_context"]
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(
        "trace="
        f"mae={trace['down_proj_mean_abs_delta']:.6g} "
        f"max={trace['down_proj_max_abs_delta']} "
        f"within={trace['down_proj_within_abs2']}/{artifact['slice']['out_dim']}"
    )


if __name__ == "__main__":
    main()
