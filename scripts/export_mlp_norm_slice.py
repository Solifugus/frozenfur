#!/usr/bin/env python3
"""Export generated post-attention RMSNorm RTL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed, sv_int
from export_block_trace import TENSOR_NAMES, tensor_file_for
from export_o_proj_slice import stats
from export_rmsnorm import read_safetensors_1d_slice, rmsnorm_reference


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def best_output_requantizer(raw: list[int], target: list[int], tolerance: int) -> dict:
    max_raw = max(abs(item) for item in raw)
    max_target = max(abs(item) for item in target)
    best = None
    for shift in range(24):
        center = round((max_target / max(1, max_raw)) * (1 << shift))
        for multiplier in range(max(1, center - 2048), center + 2049):
            outputs = [requantize_signed(value, multiplier, shift, 8) for value in raw]
            item = {
                "kind": "fixed_point_mul_shift",
                "multiplier": multiplier,
                "shift": shift,
                **stats(outputs, target, tolerance),
            }
            key = (item["max_abs_error"], item["mean_abs_error"], -item["within_tolerance"], shift, multiplier)
            if best is None or key < best[0]:
                best = (key, item, outputs)
    require(best is not None, "no mlp_norm requantizer candidate")
    return {**best[1], "outputs": best[2]}


def build_artifact(model_dir: Path, residual_dir: Path, trace_dir: Path) -> dict:
    residual_artifact = json.loads((residual_dir / "attention_residual_artifact.json").read_text())
    residual_ir = json.loads((residual_dir / "attention_residual_ir.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    require(residual_ir["op"] == "attention_residual_slice", "unexpected residual input IR")
    require(residual_artifact["slice"]["dim"] == 576, "mlp_norm expects full residual input")

    tensor_name = TENSOR_NAMES["mlp_norm"]
    weights = [
        int(round(value * 256.0))
        for value in read_safetensors_1d_slice(tensor_file_for(model_dir, tensor_name), tensor_name, 576)
    ]
    residual = residual_artifact["test_vectors"][0]["expected"]
    raw = rmsnorm_reference(residual, weights, 1)
    target = trace["checkpoints"]["mlp_norm"]["quantized"]["values"]
    tolerance = trace["tolerance_contract"]["activation_q8_abs"]
    require(len(weights) == len(residual) == len(raw) == len(target) == 576, "mlp_norm vector length mismatch")

    best = best_output_requantizer(raw, target, tolerance)
    expected = best["outputs"]
    del best["outputs"]

    return {
        "source": "smollm2_mlp_norm_slice",
        "source_residual": str(residual_dir / "attention_residual_ir.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "model_dir": str(model_dir),
        "tensor_name": tensor_name,
        "nodes": ["attn_residual", "mlp_norm"],
        "slice": {
            "dim": 576,
            "dimension_slice": False,
        },
        "placement": {
            "device": "chip1",
            "block": "block1_mlp",
            "partition_kind": "layer_block",
        },
        "numeric": {
            "input_width": 8,
            "weight_width": 16,
            "raw_output_width": 16,
            "output_width": 8,
            "acc_width": 48,
            "eps": 1,
            "weight_scale": 1.0 / 256.0,
            "attn_residual_checkpoint_scale": trace["checkpoints"]["attn_residual"]["quantized"]["scale"],
            "mlp_norm_checkpoint_scale": trace["checkpoints"]["mlp_norm"]["quantized"]["scale"],
            "output_requantizer": best,
        },
        "trace_context": {
            "mlp_norm_checkpoint_q8": target,
            "mlp_norm_expected_delta": [out - ref for out, ref in zip(expected, target)],
            "mlp_norm_max_abs_delta": best["max_abs_error"],
            "mlp_norm_mean_abs_delta": best["mean_abs_error"],
            "mlp_norm_within_abs2": best["within_tolerance"],
            "mlp_norm_tolerance": tolerance,
        },
        "weights_q8": weights,
        "test_vectors": [
            {
                "input": residual,
                "raw_rmsnorm": raw,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    return {
        "ir_version": 1,
        "op": "mlp_norm_slice",
        "name": "smollm2.block0.mlp_norm.slice",
        "source": {
            "residual": artifact["source_residual"],
            "trace": artifact["source_trace"],
            "tensor_name": artifact["tensor_name"],
            "nodes": artifact["nodes"],
        },
        "shape": {"dim": artifact["slice"]["dim"]},
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": numeric["input_width"]},
            "weight": {"dtype": "int", "signed": True, "bits": numeric["weight_width"], "scale": numeric["weight_scale"]},
            "raw_output": {"dtype": "int", "signed": True, "bits": numeric["raw_output_width"]},
            "output": {"dtype": "int", "signed": True, "bits": numeric["output_width"]},
            "accumulator": {"dtype": "int", "signed": True, "bits": numeric["acc_width"]},
            "output_requantizer": numeric["output_requantizer"],
        },
        "normalization": {
            "kind": "rmsnorm",
            "eps": numeric["eps"],
            "denominator": "power2_mean_square_shift",
        },
        "schedule": {
            "kind": "serial_rmsnorm_then_q8_requantize",
            "nodes": [{"id": "mlp_norm", "schedule": "serial"}],
            "handshake": "start_busy_done",
        },
        "placement": artifact["placement"],
        "backend": {
            "engine": "rtl/rmsnorm_serial_engine.sv",
            "wrapper": "mlp_norm_generated.sv",
            "testbench": "tb_mlp_norm_generated.sv",
        },
    }


def render_wrapper(artifact: dict) -> str:
    dim = artifact["slice"]["dim"]
    numeric = artifact["numeric"]
    req = numeric["output_requantizer"]
    weight_assigns = "\n".join(
        f"    assign weight_vec[{idx}*WEIGHT_W +: WEIGHT_W] = {sv_int(value, numeric['weight_width'])};"
        for idx, value in enumerate(artifact["weights_q8"])
    )
    return f"""`timescale 1ns/1ps

module mlp_norm_generated #(
    parameter int DIM = {dim},
    parameter int IN_W = {numeric["input_width"]},
    parameter int WEIGHT_W = {numeric["weight_width"]},
    parameter int RAW_OUT_W = {numeric["raw_output_width"]},
    parameter int OUT_W = {numeric["output_width"]},
    parameter int ACC_W = {numeric["acc_width"]},
    parameter int EPS = {numeric["eps"]},
    parameter int REQUANT_MUL = {req["multiplier"]},
    parameter int REQUANT_SHIFT = {req["shift"]}
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic signed [DIM*OUT_W-1:0] output_vec
);

    logic signed [DIM*WEIGHT_W-1:0] weight_vec;
    logic signed [DIM*RAW_OUT_W-1:0] raw_output_vec;

{weight_assigns}

    rmsnorm_serial_engine #(
        .DIM(DIM),
        .IN_W(IN_W),
        .WEIGHT_W(WEIGHT_W),
        .OUT_W(RAW_OUT_W),
        .ACC_W(ACC_W),
        .EPS(EPS)
    ) engine (
        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
        .weight_vec(weight_vec),
        .busy(busy),
        .done(done),
        .output_vec(raw_output_vec)
    );

    function automatic logic signed [OUT_W-1:0] requantize_raw(
        input logic signed [RAW_OUT_W-1:0] value
    );
        logic signed [ACC_W-1:0] scaled;
        logic signed [ACC_W-1:0] shifted;
        logic signed [ACC_W-1:0] out_max;
        logic signed [ACC_W-1:0] out_min;
        begin
            scaled = ACC_W'(value) * ACC_W'(REQUANT_MUL);
            shifted = scaled >>> REQUANT_SHIFT;
            out_max = {{{{(ACC_W-OUT_W){{1'b0}}}}, 1'b0, {{(OUT_W-1){{1'b1}}}}}};
            out_min = {{{{(ACC_W-OUT_W){{1'b1}}}}, 1'b1, {{(OUT_W-1){{1'b0}}}}}};
            if (shifted > out_max) begin
                requantize_raw = {{1'b0, {{(OUT_W-1){{1'b1}}}}}};
            end else if (shifted < out_min) begin
                requantize_raw = {{1'b1, {{(OUT_W-1){{1'b0}}}}}};
            end else begin
                requantize_raw = shifted[OUT_W-1:0];
            end
        end
    endfunction

    genvar idx;
    generate
        for (idx = 0; idx < DIM; idx = idx + 1) begin : output_rows
            assign output_vec[idx*OUT_W +: OUT_W] = requantize_raw(raw_output_vec[idx*RAW_OUT_W +: RAW_OUT_W]);
        end
    endgenerate
endmodule
"""


def render_tb(artifact: dict) -> str:
    dim = artifact["slice"]["dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["output_width"]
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

module tb_mlp_norm_generated;
    localparam int DIM = {dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic signed [DIM*IN_W-1:0] input_vec;
    logic signed [DIM*OUT_W-1:0] output_vec;
    logic signed [DIM*OUT_W-1:0] expected_vec;
    int errors;

    mlp_norm_generated dut (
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
        $dumpfile("build/mlp_norm_generated.vcd");
        $dumpvars(0, tb_mlp_norm_generated);
        input_vec = '0;
        expected_vec = '0;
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
        for (int idx = 0; idx < DIM; idx = idx + 1) begin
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--residual-dir", type=Path, default=Path("generated/smollm2_block_attention_residual"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_mlp_norm"))
    args = parser.parse_args()

    artifact = build_artifact(args.model_dir, args.residual_dir, args.trace_dir)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "mlp_norm_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "mlp_norm_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "mlp_norm_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_mlp_norm_generated.sv").write_text(render_tb(artifact))
    trace_context = artifact["trace_context"]
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(
        "trace="
        f"mae={trace_context['mlp_norm_mean_abs_delta']:.6g} "
        f"max={trace_context['mlp_norm_max_abs_delta']} "
        f"within={trace_context['mlp_norm_within_abs2']}/{artifact['slice']['dim']}"
    )


if __name__ == "__main__":
    main()
