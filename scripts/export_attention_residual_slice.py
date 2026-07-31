#!/usr/bin/env python3
"""Export calibrated attention residual add RTL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import requantize_signed, sv_int
from export_block_trace import deterministic_hidden
from export_o_proj_slice import stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def best_residual_requantizer(
    hidden: list[int],
    o_proj: list[int],
    target: list[int],
    tolerance: int,
    hidden_scale: float,
    o_proj_scale: float,
    residual_scale: float,
) -> dict:
    require(hidden_scale > 0.0, "hidden scale must be positive")
    require(o_proj_scale > 0.0, "o_proj scale must be positive")
    require(residual_scale > 0.0, "residual scale must be positive")
    best = None
    for shift in range(16):
        hidden_center = round((hidden_scale / residual_scale) * (1 << shift))
        o_proj_center = round((o_proj_scale / residual_scale) * (1 << shift))
        for hidden_multiplier in range(max(1, hidden_center - 64), hidden_center + 65):
            for o_proj_multiplier in range(max(1, o_proj_center - 64), o_proj_center + 65):
                outputs = [
                    requantize_signed(hidden_multiplier * hval + o_proj_multiplier * oval, 1, shift, 8)
                    for hval, oval in zip(hidden, o_proj)
                ]
                item = {
                    "kind": "two_input_fixed_point_mul_shift_saturating_add",
                    "hidden_multiplier": hidden_multiplier,
                    "o_proj_multiplier": o_proj_multiplier,
                    "shift": shift,
                    **stats(outputs, target, tolerance),
                }
                key = (item["mean_abs_error"], item["max_abs_error"], -item["within_tolerance"], shift, hidden_multiplier, o_proj_multiplier)
                if best is None or key < best[0]:
                    best = (key, item, outputs)
    require(best is not None, "no residual requantizer candidate")
    return {**best[1], "outputs": best[2]}


def build_artifact(o_proj_dir: Path, trace_dir: Path) -> dict:
    o_proj_artifact = json.loads((o_proj_dir / "o_proj_slice_artifact.json").read_text())
    o_proj_ir = json.loads((o_proj_dir / "o_proj_slice_ir.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    require(o_proj_ir["op"] == "o_proj_slice", "unexpected o_proj input IR")
    require(o_proj_artifact["slice"]["out_dim"] == 576, "attention residual expects full o_proj")
    require(o_proj_artifact["numeric"]["qlinear_requantization"] == "per_row_fixed_point_mul_shift", "expected per-row o_proj")

    hidden = [int(round(value * 128.0)) for value in deterministic_hidden(576).tolist()]
    o_proj = o_proj_artifact["test_vectors"][0]["expected"]
    target = trace["checkpoints"]["attn_residual"]["quantized"]["values"]
    tolerance = trace["tolerance_contract"]["activation_q8_abs"]
    require(len(hidden) == len(o_proj) == len(target) == 576, "residual vector length mismatch")
    hidden_scale = trace["execution"]["input"]["scale"]
    o_proj_scale = trace["checkpoints"]["o_proj"]["quantized"]["scale"]
    residual_scale = trace["checkpoints"]["attn_residual"]["quantized"]["scale"]
    best = best_residual_requantizer(hidden, o_proj, target, tolerance, hidden_scale, o_proj_scale, residual_scale)
    expected = best["outputs"]
    del best["outputs"]

    return {
        "source": "smollm2_attention_residual_slice",
        "source_o_proj": str(o_proj_dir / "o_proj_slice_ir.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "nodes": ["o_proj", "attn_residual"],
        "slice": {
            "dim": 576,
            "dimension_slice": False,
        },
        "placement": {
            "device": "chip0",
            "block": "block0_attention",
            "partition_kind": "layer_block",
        },
        "numeric": {
            "input_width": 8,
            "output_width": 8,
            "acc_width": 24,
            "hidden_input_scale": hidden_scale,
            "o_proj_checkpoint_scale": o_proj_scale,
            "attn_residual_checkpoint_scale": residual_scale,
            "requantizer": best,
        },
        "trace_context": {
            "attn_residual_checkpoint_q8": target,
            "attn_residual_checkpoint_scale": trace["checkpoints"]["attn_residual"]["quantized"]["scale"],
            "attn_residual_expected_delta": [out - ref for out, ref in zip(expected, target)],
            "attn_residual_max_abs_delta": best["max_abs_error"],
            "attn_residual_mean_abs_delta": best["mean_abs_error"],
            "attn_residual_within_abs2": best["within_tolerance"],
            "attn_residual_tolerance": tolerance,
        },
        "test_vectors": [
            {
                "hidden_input": hidden,
                "o_proj_input": o_proj,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    return {
        "ir_version": 1,
        "op": "attention_residual_slice",
        "name": "smollm2.block0.attn_residual.slice",
        "source": {
            "o_proj": artifact["source_o_proj"],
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
            "kind": "element_parallel_saturating_residual_add",
            "nodes": [{"id": "attn_residual", "schedule": "element_parallel"}],
        },
        "placement": artifact["placement"],
        "backend": {
            "wrapper": "attention_residual_generated.sv",
            "testbench": "tb_attention_residual_generated.sv",
        },
    }


def render_wrapper(artifact: dict) -> str:
    dim = artifact["slice"]["dim"]
    numeric = artifact["numeric"]
    req = numeric["requantizer"]
    return f"""`timescale 1ns/1ps

module attention_residual_generated #(
    parameter int DIM = {dim},
    parameter int IN_W = {numeric["input_width"]},
    parameter int OUT_W = {numeric["output_width"]},
    parameter int ACC_W = {numeric["acc_width"]},
    parameter int HIDDEN_MUL = {req["hidden_multiplier"]},
    parameter int O_PROJ_MUL = {req["o_proj_multiplier"]},
    parameter int SHIFT = {req["shift"]}
) (
    input  logic signed [DIM*IN_W-1:0] hidden_vec,
    input  logic signed [DIM*IN_W-1:0] o_proj_vec,
    output logic signed [DIM*OUT_W-1:0] output_vec
);

    function automatic logic signed [OUT_W-1:0] residual_at(
        input logic signed [IN_W-1:0] hidden_value,
        input logic signed [IN_W-1:0] o_proj_value
    );
        logic signed [ACC_W-1:0] scaled;
        logic signed [ACC_W-1:0] shifted;
        logic signed [ACC_W-1:0] out_max;
        logic signed [ACC_W-1:0] out_min;
        begin
            scaled = ACC_W'(hidden_value) * ACC_W'(HIDDEN_MUL) + ACC_W'(o_proj_value) * ACC_W'(O_PROJ_MUL);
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
                hidden_vec[idx*IN_W +: IN_W],
                o_proj_vec[idx*IN_W +: IN_W]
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
    hidden_assigns = "\n".join(
        f"        hidden_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["hidden_input"])
    )
    o_proj_assigns = "\n".join(
        f"        o_proj_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["o_proj_input"])
    )
    expected_assigns = "\n".join(
        f"        expected_vec[{idx}*OUT_W +: OUT_W] = {sv_int(value, output_w)};"
        for idx, value in enumerate(vec["expected"])
    )
    display_dim = 32
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    return f"""`timescale 1ns/1ps

module tb_attention_residual_generated;
    localparam int DIM = {dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic signed [DIM*IN_W-1:0] hidden_vec;
    logic signed [DIM*IN_W-1:0] o_proj_vec;
    logic signed [DIM*OUT_W-1:0] output_vec;
    logic signed [DIM*OUT_W-1:0] expected_vec;
    int errors;

    attention_residual_generated dut (
        .hidden_vec(hidden_vec),
        .o_proj_vec(o_proj_vec),
        .output_vec(output_vec)
    );

    function automatic logic signed [OUT_W-1:0] out_at(input int idx);
        out_at = output_vec[idx*OUT_W +: OUT_W];
    endfunction

    function automatic logic signed [OUT_W-1:0] expected_at(input int idx);
        expected_at = expected_vec[idx*OUT_W +: OUT_W];
    endfunction

    initial begin
        $dumpfile("build/attention_residual_generated.vcd");
        $dumpvars(0, tb_attention_residual_generated);
        hidden_vec = '0;
        o_proj_vec = '0;
        expected_vec = '0;
        errors = 0;
{hidden_assigns}
{o_proj_assigns}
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
    parser.add_argument("--o-proj-dir", type=Path, default=Path("generated/smollm2_block_o_proj_full_perrow"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_attention_residual"))
    args = parser.parse_args()

    artifact = build_artifact(args.o_proj_dir, args.trace_dir)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "attention_residual_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "attention_residual_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "attention_residual_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_attention_residual_generated.sv").write_text(render_tb(artifact))
    trace_context = artifact["trace_context"]
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(
        "trace="
        f"mae={trace_context['attn_residual_mean_abs_delta']:.6g} "
        f"max={trace_context['attn_residual_max_abs_delta']} "
        f"within={trace_context['attn_residual_within_abs2']}/{artifact['slice']['dim']}"
    )


if __name__ == "__main__":
    main()
