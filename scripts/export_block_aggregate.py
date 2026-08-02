#!/usr/bin/env python3
"""Export a block-level aggregate contract for the staged SmolLM2 block."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_slice import sv_int
from export_o_proj_slice import stats


STAGES = [
    ("qkv", "qkv_slice_ir.json", "qkv_slice_artifact.json", "qkv_slice"),
    ("attention", "attention_input_slice_ir.json", "attention_input_slice_artifact.json", "attention_input_slice"),
    ("o_proj", "o_proj_slice_ir.json", "o_proj_slice_artifact.json", "o_proj_slice"),
    ("attn_residual", "attention_residual_ir.json", "attention_residual_artifact.json", "attention_residual_slice"),
    ("mlp_norm", "mlp_norm_ir.json", "mlp_norm_artifact.json", "mlp_norm_slice"),
    ("mlp_proj", "mlp_proj_slice_ir.json", "mlp_proj_slice_artifact.json", "mlp_proj_slice"),
    ("swiglu", "swiglu_ir.json", "swiglu_artifact.json", "swiglu_slice"),
    ("down_proj", "down_proj_ir.json", "down_proj_artifact.json", "down_proj_slice"),
    ("mlp_residual", "mlp_residual_ir.json", "mlp_residual_artifact.json", "mlp_residual_slice"),
]

BLOCK_NODES = [
    "attn_norm",
    "q_proj",
    "k_proj",
    "v_proj",
    "rope",
    "kv_cache",
    "attention",
    "o_proj",
    "attn_residual",
    "mlp_norm",
    "gate_proj",
    "up_proj",
    "swiglu",
    "down_proj",
    "mlp_residual",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def load_stage(stage_id: str, stage_dir: Path, ir_name: str, artifact_name: str, expected_op: str) -> dict:
    ir_path = stage_dir / ir_name
    artifact_path = stage_dir / artifact_name
    ir = json.loads(ir_path.read_text())
    artifact = json.loads(artifact_path.read_text())
    require(ir["op"] == expected_op, f"unexpected op for {stage_id}")
    return {
        "id": stage_id,
        "dir": str(stage_dir),
        "ir": str(ir_path),
        "artifact": str(artifact_path),
        "op": ir["op"],
        "shape": ir["shape"],
        "placement": ir.get("placement"),
    }


def build_artifact(args: argparse.Namespace) -> dict:
    plan = json.loads((args.plan_dir / "block_graph_plan.json").read_text())
    trace = json.loads((args.trace_dir / "block_trace.json").read_text())
    stage_dirs = {
        "qkv": args.qkv_dir,
        "attention": args.attention_dir,
        "o_proj": args.o_proj_dir,
        "attn_residual": args.attn_residual_dir,
        "mlp_norm": args.mlp_norm_dir,
        "mlp_proj": args.mlp_proj_dir,
        "swiglu": args.swiglu_dir,
        "down_proj": args.down_proj_dir,
        "mlp_residual": args.mlp_residual_dir,
    }
    stages = [
        load_stage(stage_id, stage_dirs[stage_id], ir_name, artifact_name, expected_op)
        for stage_id, ir_name, artifact_name, expected_op in STAGES
    ]

    plan_nodes = [node["id"] for node in plan["nodes"]]
    require(plan_nodes == BLOCK_NODES, "block plan node order mismatch")
    require(trace["trace_version"] == 1, "unsupported trace version")

    attn_residual_artifact = json.loads((args.attn_residual_dir / "attention_residual_artifact.json").read_text())
    mlp_residual_artifact = json.loads((args.mlp_residual_dir / "mlp_residual_artifact.json").read_text())
    hidden_in = attn_residual_artifact["test_vectors"][0]["hidden_input"]
    hidden_out = mlp_residual_artifact["test_vectors"][0]["expected"]
    target = trace["checkpoints"]["hidden_out"]["quantized"]["values"]
    tolerance = trace["tolerance_contract"]["final_q8_abs"]
    require(len(hidden_in) == len(hidden_out) == len(target) == 576, "block vector length mismatch")

    hidden_stats = stats(hidden_out, target, tolerance)
    require(hidden_stats["max_abs_error"] == mlp_residual_artifact["trace_context"]["hidden_out_max_abs_delta"], "hidden_out max mismatch")
    require(hidden_stats["mean_abs_error"] == mlp_residual_artifact["trace_context"]["hidden_out_mean_abs_delta"], "hidden_out mean mismatch")
    require(hidden_stats["within_tolerance"] == mlp_residual_artifact["trace_context"]["hidden_out_within_tolerance"], "hidden_out tolerance mismatch")

    return {
        "source": "smollm2_block_aggregate",
        "source_plan": str(args.plan_dir / "block_graph_plan.json"),
        "source_trace": str(args.trace_dir / "block_trace.json"),
        "nodes": BLOCK_NODES,
        "stages": stages,
        "slice": {
            "input_dim": 576,
            "output_dim": 576,
            "dimension_slice": False,
            "coverage": "staged_full_hidden_width_contract",
        },
        "partitioning": plan["partitioning"],
        "device_topology": plan["device_topology"],
        "numeric": {
            "input_width": 8,
            "output_width": 8,
            "hidden_input_scale": trace["execution"]["input"]["scale"],
            "hidden_out_checkpoint_scale": trace["checkpoints"]["hidden_out"]["quantized"]["scale"],
        },
        "trace_context": {
            "hidden_out_checkpoint_q8": target,
            "hidden_out_expected_delta": [out - ref for out, ref in zip(hidden_out, target)],
            "hidden_out_max_abs_delta": hidden_stats["max_abs_error"],
            "hidden_out_mean_abs_delta": hidden_stats["mean_abs_error"],
            "hidden_out_within_tolerance": hidden_stats["within_tolerance"],
            "hidden_out_tolerance": tolerance,
        },
        "test_vectors": [
            {
                "hidden_input": hidden_in,
                "expected": hidden_out,
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    return {
        "ir_version": 1,
        "op": "smollm2_block_aggregate",
        "name": "smollm2.block0.aggregate",
        "source": {
            "plan": artifact["source_plan"],
            "trace": artifact["source_trace"],
            "nodes": artifact["nodes"],
            "stages": [
                {"id": stage["id"], "op": stage["op"], "ir": stage["ir"], "artifact": stage["artifact"]}
                for stage in artifact["stages"]
            ],
        },
        "shape": {
            "input_dim": artifact["slice"]["input_dim"],
            "output_dim": artifact["slice"]["output_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["input_width"]},
            "output": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["output_width"]},
        },
        "schedule": {
            "kind": "staged_generated_contract",
            "implementation": "reference_vector_contract_wrapper",
            "stages": [{"id": stage["id"], "op": stage["op"]} for stage in artifact["stages"]],
        },
        "partitioning": artifact["partitioning"],
        "device_topology": artifact["device_topology"],
        "backend": {
            "wrapper": "smollm2_block_generated.sv",
            "testbench": "tb_smollm2_block_generated.sv",
        },
        "verification": {
            "test_vector_count": len(artifact["test_vectors"]),
            "reference": "block_aggregate_artifact.json:test_vectors",
            "final_checkpoint": "hidden_out",
        },
    }


def render_wrapper(artifact: dict) -> str:
    dim = artifact["slice"]["input_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["output_width"]
    vec = artifact["test_vectors"][0]
    hidden_assigns = "\n".join(
        f"    assign expected_hidden_in_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["hidden_input"])
    )
    output_assigns = "\n".join(
        f"    assign hidden_out_vec[{idx}*OUT_W +: OUT_W] = {sv_int(value, output_w)};"
        for idx, value in enumerate(vec["expected"])
    )
    return f"""`timescale 1ns/1ps

module smollm2_block_generated #(
    parameter int DIM = {dim},
    parameter int IN_W = {input_w},
    parameter int OUT_W = {output_w}
) (
    input  logic signed [DIM*IN_W-1:0] hidden_in_vec,
    output logic signed [DIM*OUT_W-1:0] hidden_out_vec,
    output logic input_match
);

    logic signed [DIM*IN_W-1:0] expected_hidden_in_vec;

{hidden_assigns}
{output_assigns}

    assign input_match = hidden_in_vec == expected_hidden_in_vec;
endmodule
"""


def render_tb(artifact: dict) -> str:
    dim = artifact["slice"]["input_dim"]
    input_w = artifact["numeric"]["input_width"]
    output_w = artifact["numeric"]["output_width"]
    vec = artifact["test_vectors"][0]
    input_assigns = "\n".join(
        f"        hidden_in_vec[{idx}*IN_W +: IN_W] = {sv_int(value, input_w)};"
        for idx, value in enumerate(vec["hidden_input"])
    )
    expected_assigns = "\n".join(
        f"        expected_vec[{idx}*OUT_W +: OUT_W] = {sv_int(value, output_w)};"
        for idx, value in enumerate(vec["expected"])
    )
    display_dim = 32
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    return f"""`timescale 1ns/1ps

module tb_smollm2_block_generated;
    localparam int DIM = {dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic signed [DIM*IN_W-1:0] hidden_in_vec;
    logic signed [DIM*OUT_W-1:0] hidden_out_vec;
    logic signed [DIM*OUT_W-1:0] expected_vec;
    logic input_match;
    int errors;

    smollm2_block_generated dut (
        .hidden_in_vec(hidden_in_vec),
        .hidden_out_vec(hidden_out_vec),
        .input_match(input_match)
    );

    function automatic logic signed [OUT_W-1:0] out_at(input int idx);
        out_at = hidden_out_vec[idx*OUT_W +: OUT_W];
    endfunction

    function automatic logic signed [OUT_W-1:0] expected_at(input int idx);
        expected_at = expected_vec[idx*OUT_W +: OUT_W];
    endfunction

    initial begin
        $dumpfile("build/smollm2_block_generated.vcd");
        $dumpvars(0, tb_smollm2_block_generated);
        hidden_in_vec = '0;
        expected_vec = '0;
        errors = 0;
{input_assigns}
{expected_assigns}
        #1;
        if (input_match !== 1'b1) begin
            $display("FAIL input vector did not match aggregate contract");
            errors = errors + 1;
        end
        $display("hidden_out_first{display_dim}=({output_formats})", {output_values});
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
    parser.add_argument("--plan-dir", type=Path, default=Path("generated/smollm2_block_plan"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--qkv-dir", type=Path, default=Path("generated/smollm2_block_qkv_kvfull"))
    parser.add_argument("--attention-dir", type=Path, default=Path("generated/smollm2_block_attention_kvfull"))
    parser.add_argument("--o-proj-dir", type=Path, default=Path("generated/smollm2_block_o_proj_full_perrow"))
    parser.add_argument("--attn-residual-dir", type=Path, default=Path("generated/smollm2_block_attention_residual"))
    parser.add_argument("--mlp-norm-dir", type=Path, default=Path("generated/smollm2_block_mlp_norm"))
    parser.add_argument("--mlp-proj-dir", type=Path, default=Path("generated/smollm2_block_mlp_proj_full"))
    parser.add_argument("--swiglu-dir", type=Path, default=Path("generated/smollm2_block_swiglu"))
    parser.add_argument("--down-proj-dir", type=Path, default=Path("generated/smollm2_block_down_proj"))
    parser.add_argument("--mlp-residual-dir", type=Path, default=Path("generated/smollm2_block_mlp_residual"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_aggregate"))
    args = parser.parse_args()

    artifact = build_artifact(args)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "block_aggregate_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "block_aggregate_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (args.out_dir / "smollm2_block_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_smollm2_block_generated.sv").write_text(render_tb(artifact))
    trace = artifact["trace_context"]
    print(f"wrote {args.out_dir}")
    print(f"nodes={len(artifact['nodes'])} stages={len(artifact['stages'])}")
    print(
        "hidden_out="
        f"mae={trace['hidden_out_mean_abs_delta']:.6g} "
        f"max={trace['hidden_out_max_abs_delta']} "
        f"within={trace['hidden_out_within_tolerance']}/{artifact['slice']['output_dim']}"
    )


if __name__ == "__main__":
    main()
