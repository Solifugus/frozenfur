#!/usr/bin/env python3
"""Export generated SwiGLU activation RTL."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from export_block_slice import requantize_signed, sv_int
from export_o_proj_slice import stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def build_lut(gate_scale: float, up_scale: float, output_scale: float, shift: int) -> list[int]:
    lut = []
    for qval in range(-128, 128):
        gate_float = qval * gate_scale
        clipped = max(-60.0, min(60.0, gate_float))
        silu = gate_float / (1.0 + math.exp(-clipped))
        lut.append(round((silu * up_scale / output_scale) * (1 << shift)))
    return lut


def swiglu_outputs(gate: list[int], up: list[int], lut: list[int], shift: int) -> list[int]:
    return [requantize_signed(lut[gval + 128] * uval, 1, shift, 8) for gval, uval in zip(gate, up)]


def build_artifact(mlp_proj_dir: Path, trace_dir: Path) -> dict:
    mlp_proj_artifact = json.loads((mlp_proj_dir / "mlp_proj_slice_artifact.json").read_text())
    mlp_proj_ir = json.loads((mlp_proj_dir / "mlp_proj_slice_ir.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    require(mlp_proj_ir["op"] == "mlp_proj_slice", "unexpected MLP projection input IR")
    require(mlp_proj_artifact["slice"]["projection_rows"]["gate_proj"] == 1536, "SwiGLU expects full gate projection")
    require(mlp_proj_artifact["slice"]["projection_rows"]["up_proj"] == 1536, "SwiGLU expects full up projection")

    vec = mlp_proj_artifact["test_vectors"][0]
    gate = vec["gate_expected"]
    up = vec["up_expected"]
    target = trace["checkpoints"]["swiglu"]["quantized"]["values"]
    require(len(gate) == len(up) == len(target) == 1536, "SwiGLU vector length mismatch")

    shift = 8
    gate_scale = trace["checkpoints"]["gate_proj"]["quantized"]["scale"]
    up_scale = trace["checkpoints"]["up_proj"]["quantized"]["scale"]
    output_scale = trace["checkpoints"]["swiglu"]["quantized"]["scale"]
    lut = build_lut(gate_scale, up_scale, output_scale, shift)
    expected = swiglu_outputs(gate, up, lut, shift)
    tolerance = trace["tolerance_contract"]["activation_q8_abs"]
    output_stats = stats(expected, target, tolerance)

    return {
        "source": "smollm2_swiglu_slice",
        "source_mlp_proj": str(mlp_proj_dir / "mlp_proj_slice_ir.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "nodes": ["gate_proj", "up_proj", "swiglu"],
        "slice": {
            "dim": 1536,
            "dimension_slice": False,
        },
        "placement": {
            "device": "chip1",
            "block": "block1_mlp",
            "partition_kind": "layer_block",
        },
        "numeric": {
            "input_width": 8,
            "lut_width": 16,
            "acc_width": 32,
            "output_width": 8,
            "gate_scale": gate_scale,
            "up_scale": up_scale,
            "swiglu_scale": output_scale,
            "lut_shift": shift,
        },
        "activation": {
            "kind": "silu_lut_then_multiply",
            "gate_lut": lut,
        },
        "trace_context": {
            "swiglu_checkpoint_q8": target,
            "swiglu_expected_delta": [out - ref for out, ref in zip(expected, target)],
            "swiglu_max_abs_delta": output_stats["max_abs_error"],
            "swiglu_mean_abs_delta": output_stats["mean_abs_error"],
            "swiglu_within_abs2": output_stats["within_tolerance"],
            "swiglu_tolerance": tolerance,
        },
        "test_vectors": [
            {
                "gate_input": gate,
                "up_input": up,
                "expected": expected,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    numeric = artifact["numeric"]
    return {
        "ir_version": 1,
        "op": "swiglu_slice",
        "name": "smollm2.block0.swiglu.slice",
        "source": {
            "mlp_proj": artifact["source_mlp_proj"],
            "trace": artifact["source_trace"],
            "nodes": artifact["nodes"],
        },
        "shape": {"dim": artifact["slice"]["dim"]},
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": numeric["input_width"]},
            "lut": {"dtype": "int", "signed": True, "bits": numeric["lut_width"], "shift": numeric["lut_shift"]},
            "accumulator": {"dtype": "int", "signed": True, "bits": numeric["acc_width"]},
            "output": {"dtype": "int", "signed": True, "bits": numeric["output_width"]},
        },
        "activation": {
            "kind": "swiglu",
            "approximation": "gate_silu_lut_times_up",
            "lut_entries": 256,
        },
        "schedule": {
            "kind": "element_parallel_swiglu_lut_multiply",
            "nodes": [{"id": "swiglu", "schedule": "element_parallel"}],
        },
        "placement": artifact["placement"],
        "backend": {
            "wrapper": "swiglu_generated.sv",
            "testbench": "tb_swiglu_generated.sv",
        },
    }


def render_lut_case(lut: list[int]) -> str:
    cases = "\n".join(
        f"            8'd{idx}: silu_lut_at = {sv_int(value, 16)};"
        for idx, value in enumerate(lut)
    )
    return f"""    function automatic logic signed [LUT_W-1:0] silu_lut_at(input logic [7:0] index);
        begin
            case (index)
{cases}
            default: silu_lut_at = '0;
            endcase
        end
    endfunction
"""


def render_wrapper(artifact: dict) -> str:
    dim = artifact["slice"]["dim"]
    numeric = artifact["numeric"]
    lut_case = render_lut_case(artifact["activation"]["gate_lut"])
    return f"""`timescale 1ns/1ps

module swiglu_generated #(
    parameter int DIM = {dim},
    parameter int IN_W = {numeric["input_width"]},
    parameter int LUT_W = {numeric["lut_width"]},
    parameter int ACC_W = {numeric["acc_width"]},
    parameter int OUT_W = {numeric["output_width"]},
    parameter int LUT_SHIFT = {numeric["lut_shift"]}
) (
    input  logic signed [DIM*IN_W-1:0] gate_vec,
    input  logic signed [DIM*IN_W-1:0] up_vec,
    output logic signed [DIM*OUT_W-1:0] output_vec
);

{lut_case}
    function automatic logic signed [OUT_W-1:0] swiglu_at(
        input logic signed [IN_W-1:0] gate_value,
        input logic signed [IN_W-1:0] up_value
    );
        logic [7:0] lut_index;
        logic signed [LUT_W-1:0] lut_value;
        logic signed [ACC_W-1:0] product;
        logic signed [ACC_W-1:0] shifted;
        logic signed [ACC_W-1:0] out_max;
        logic signed [ACC_W-1:0] out_min;
        begin
            lut_index = 8'(int'(gate_value) + 128);
            lut_value = silu_lut_at(lut_index);
            product = ACC_W'(lut_value) * ACC_W'(up_value);
            shifted = product >>> LUT_SHIFT;
            out_max = {{{{(ACC_W-OUT_W){{1'b0}}}}, 1'b0, {{(OUT_W-1){{1'b1}}}}}};
            out_min = {{{{(ACC_W-OUT_W){{1'b1}}}}, 1'b1, {{(OUT_W-1){{1'b0}}}}}};
            if (shifted > out_max) begin
                swiglu_at = {{1'b0, {{(OUT_W-1){{1'b1}}}}}};
            end else if (shifted < out_min) begin
                swiglu_at = {{1'b1, {{(OUT_W-1){{1'b0}}}}}};
            end else begin
                swiglu_at = shifted[OUT_W-1:0];
            end
        end
    endfunction

    genvar idx;
    generate
        for (idx = 0; idx < DIM; idx = idx + 1) begin : swiglu_rows
            assign output_vec[idx*OUT_W +: OUT_W] = swiglu_at(
                gate_vec[idx*IN_W +: IN_W],
                up_vec[idx*IN_W +: IN_W]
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
    gate_assigns = "\n".join(
        f"        gate_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["gate_input"])
    )
    up_assigns = "\n".join(
        f"        up_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["up_input"])
    )
    expected_assigns = "\n".join(
        f"        expected_vec[{idx}*OUT_W +: OUT_W] = {sv_int(value, output_w)};"
        for idx, value in enumerate(vec["expected"])
    )
    display_dim = 32
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    return f"""`timescale 1ns/1ps

module tb_swiglu_generated;
    localparam int DIM = {dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic signed [DIM*IN_W-1:0] gate_vec;
    logic signed [DIM*IN_W-1:0] up_vec;
    logic signed [DIM*OUT_W-1:0] output_vec;
    logic signed [DIM*OUT_W-1:0] expected_vec;
    int errors;

    swiglu_generated dut (
        .gate_vec(gate_vec),
        .up_vec(up_vec),
        .output_vec(output_vec)
    );

    function automatic logic signed [OUT_W-1:0] out_at(input int idx);
        out_at = output_vec[idx*OUT_W +: OUT_W];
    endfunction

    function automatic logic signed [OUT_W-1:0] expected_at(input int idx);
        expected_at = expected_vec[idx*OUT_W +: OUT_W];
    endfunction

    initial begin
        $dumpfile("build/swiglu_generated.vcd");
        $dumpvars(0, tb_swiglu_generated);
        /* verilator lint_off WIDTHCONCAT */
        gate_vec = '0;
        up_vec = '0;
        expected_vec = '0;
        /* verilator lint_on WIDTHCONCAT */
        errors = 0;
{gate_assigns}
{up_assigns}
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
    parser.add_argument("--mlp-proj-dir", type=Path, default=Path("generated/smollm2_block_mlp_proj_full"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_swiglu"))
    args = parser.parse_args()

    artifact = build_artifact(args.mlp_proj_dir, args.trace_dir)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "swiglu_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "swiglu_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "swiglu_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_swiglu_generated.sv").write_text(render_tb(artifact))
    trace = artifact["trace_context"]
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    print(
        "trace="
        f"mae={trace['swiglu_mean_abs_delta']:.6g} "
        f"max={trace['swiglu_max_abs_delta']} "
        f"within={trace['swiglu_within_abs2']}/{artifact['slice']['dim']}"
    )


if __name__ == "__main__":
    main()
