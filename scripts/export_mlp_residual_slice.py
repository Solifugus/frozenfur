#!/usr/bin/env python3
"""Export generated final MLP residual add RTL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_attention_residual_slice import best_residual_requantizer
from export_block_slice import requantize_signed, sv_int
from export_o_proj_slice import stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def build_artifact(attn_residual_dir: Path, down_proj_dir: Path, trace_dir: Path) -> dict:
    attn_artifact = json.loads((attn_residual_dir / "attention_residual_artifact.json").read_text())
    attn_ir = json.loads((attn_residual_dir / "attention_residual_ir.json").read_text())
    down_artifact = json.loads((down_proj_dir / "down_proj_artifact.json").read_text())
    down_ir = json.loads((down_proj_dir / "down_proj_ir.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    require(attn_ir["op"] == "attention_residual_slice", "unexpected attention residual input IR")
    require(down_ir["op"] == "down_proj_slice", "unexpected down_proj input IR")
    require(attn_artifact["slice"]["dim"] == 576, "MLP residual expects full attention residual")
    require(down_artifact["slice"]["out_dim"] == 576, "MLP residual expects full down_proj output")

    attn = attn_artifact["test_vectors"][0]["expected"]
    down = down_artifact["test_vectors"][0]["expected"]
    target = trace["checkpoints"]["hidden_out"]["quantized"]["values"]
    tolerance = trace["tolerance_contract"]["final_q8_abs"]
    require(len(attn) == len(down) == len(target) == 576, "MLP residual vector length mismatch")
    attn_scale = trace["checkpoints"]["attn_residual"]["quantized"]["scale"]
    down_scale = trace["checkpoints"]["down_proj"]["quantized"]["scale"]
    output_scale = trace["checkpoints"]["hidden_out"]["quantized"]["scale"]
    best = best_residual_requantizer(attn, down, target, tolerance, attn_scale, down_scale, output_scale)
    expected = best["outputs"]
    del best["outputs"]

    return {
        "source": "smollm2_mlp_residual_slice",
        "source_attention_residual": str(attn_residual_dir / "attention_residual_ir.json"),
        "source_down_proj": str(down_proj_dir / "down_proj_ir.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "nodes": ["attn_residual", "down_proj", "mlp_residual"],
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
            "output_width": 8,
            "acc_width": 24,
            "attn_residual_checkpoint_scale": attn_scale,
            "down_proj_checkpoint_scale": down_scale,
            "hidden_out_checkpoint_scale": output_scale,
            "requantizer": best,
        },
        "trace_context": {
            "hidden_out_checkpoint_q8": target,
            "hidden_out_checkpoint_scale": output_scale,
            "hidden_out_expected_delta": [out - ref for out, ref in zip(expected, target)],
            "hidden_out_max_abs_delta": best["max_abs_error"],
            "hidden_out_mean_abs_delta": best["mean_abs_error"],
            "hidden_out_within_tolerance": best["within_tolerance"],
            "hidden_out_tolerance": tolerance,
        },
        "test_vectors": [
            {
                "attn_residual_input": attn,
                "down_proj_input": down,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    return {
        "ir_version": 1,
        "op": "mlp_residual_slice",
        "name": "smollm2.block0.mlp_residual.slice",
        "source": {
            "attention_residual": artifact["source_attention_residual"],
            "down_proj": artifact["source_down_proj"],
            "trace": artifact["source_trace"],
            "nodes": artifact["nodes"],
        },
        "shape": {"dim": artifact["slice"]["dim"]},
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": numeric["input_width"]},
            "output": {"dtype": "int", "signed": True, "bits": numeric["output_width"]},
            "accumulator": {"dtype": "int", "signed": True, "bits": numeric["acc_width"]},
            "requantizer": numeric["requantizer"],
        },
        "schedule": {
            "kind": "element_parallel_saturating_mlp_residual_add",
            "nodes": [{"id": "mlp_residual", "schedule": "element_parallel"}],
        },
        "placement": artifact["placement"],
        "backend": {
            "wrapper": "mlp_residual_generated.sv",
            "testbench": "tb_mlp_residual_generated.sv",
        },
    }


def render_wrapper(artifact: dict) -> str:
    dim = artifact["slice"]["dim"]
    numeric = artifact["numeric"]
    req = numeric["requantizer"]
    return f"""`timescale 1ns/1ps

module mlp_residual_generated #(
    parameter int DIM = {dim},
    parameter int IN_W = {numeric["input_width"]},
    parameter int OUT_W = {numeric["output_width"]},
    parameter int ACC_W = {numeric["acc_width"]},
    parameter int ATTN_MUL = {req["hidden_multiplier"]},
    parameter int DOWN_MUL = {req["o_proj_multiplier"]},
    parameter int SHIFT = {req["shift"]}
) (
    input  logic signed [DIM*IN_W-1:0] attn_residual_vec,
    input  logic signed [DIM*IN_W-1:0] down_proj_vec,
    output logic signed [DIM*OUT_W-1:0] output_vec
);

    function automatic logic signed [OUT_W-1:0] residual_at(
        input logic signed [IN_W-1:0] attn_value,
        input logic signed [IN_W-1:0] down_value
    );
        logic signed [ACC_W-1:0] scaled;
        logic signed [ACC_W-1:0] shifted;
        logic signed [ACC_W-1:0] out_max;
        logic signed [ACC_W-1:0] out_min;
        begin
            scaled = ACC_W'(attn_value) * ACC_W'(ATTN_MUL) + ACC_W'(down_value) * ACC_W'(DOWN_MUL);
            shifted = scaled >>> SHIFT;
            out_max = {{{{(ACC_W-OUT_W){{1'b0}}}}, 1'b0, {{(OUT_W-1){{1'b1}}}}}};
            out_min = {{{{(ACC_W-OUT_W){{1'b1}}}}, 1'b1, {{(OUT_W-1){{1'b0}}}}}};
            if (shifted > out_max) begin
                residual_at = {{1'b0, {{(OUT_W-1){{1'b1}}}}}};
            end else if (shifted < out_min) begin
                residual_at = {{1'b1, {{(OUT_W-1){{1'b0}}}}}};
            end else begin
                residual_at = shifted[OUT_W-1:0];
            end
        end
    endfunction

    genvar idx;
    generate
        for (idx = 0; idx < DIM; idx = idx + 1) begin : residual_rows
            assign output_vec[idx*OUT_W +: OUT_W] = residual_at(
                attn_residual_vec[idx*IN_W +: IN_W],
                down_proj_vec[idx*IN_W +: IN_W]
            );
        end
    endgenerate
endmodule
"""


def render_tb(artifact: dict) -> str:
    dim = artifact["slice"]["dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["output_width"]
    vec = artifact["test_vectors"][0]
    attn_assigns = "\n".join(
        f"        attn_residual_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["attn_residual_input"])
    )
    down_assigns = "\n".join(
        f"        down_proj_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["down_proj_input"])
    )
    expected_assigns = "\n".join(
        f"        expected_vec[{idx}*OUT_W +: OUT_W] = {sv_int(value, output_w)};"
        for idx, value in enumerate(vec["expected"])
    )
    display_dim = 32
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    return f"""`timescale 1ns/1ps

module tb_mlp_residual_generated;
    localparam int DIM = {dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic signed [DIM*IN_W-1:0] attn_residual_vec;
    logic signed [DIM*IN_W-1:0] down_proj_vec;
    logic signed [DIM*OUT_W-1:0] output_vec;
    logic signed [DIM*OUT_W-1:0] expected_vec;
    int errors;

    mlp_residual_generated dut (
        .attn_residual_vec(attn_residual_vec),
        .down_proj_vec(down_proj_vec),
        .output_vec(output_vec)
    );

    function automatic logic signed [OUT_W-1:0] out_at(input int idx);
        out_at = output_vec[idx*OUT_W +: OUT_W];
    endfunction

    function automatic logic signed [OUT_W-1:0] expected_at(input int idx);
        expected_at = expected_vec[idx*OUT_W +: OUT_W];
    endfunction

    initial begin
        $dumpfile("build/mlp_residual_generated.vcd");
        $dumpvars(0, tb_mlp_residual_generated);
        attn_residual_vec = '0;
        down_proj_vec = '0;
        expected_vec = '0;
        errors = 0;
{attn_assigns}
{down_assigns}
{expected_assigns}
        #1;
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
    parser.add_argument("--attn-residual-dir", type=Path, default=Path("generated/smollm2_block_attention_residual"))
    parser.add_argument("--down-proj-dir", type=Path, default=Path("generated/smollm2_block_down_proj"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_mlp_residual"))
    args = parser.parse_args()

    artifact = build_artifact(args.attn_residual_dir, args.down_proj_dir, args.trace_dir)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "mlp_residual_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "mlp_residual_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "mlp_residual_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_mlp_residual_generated.sv").write_text(render_tb(artifact))
    trace = artifact["trace_context"]
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(
        "trace="
        f"mae={trace['hidden_out_mean_abs_delta']:.6g} "
        f"max={trace['hidden_out_max_abs_delta']} "
        f"within={trace['hidden_out_within_tolerance']}/{artifact['slice']['dim']}"
    )


if __name__ == "__main__":
    main()
