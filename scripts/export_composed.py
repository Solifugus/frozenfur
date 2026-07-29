#!/usr/bin/env python3
"""Export a tiny generated composition: RMSNorm slice feeding qlinear slice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def sv_int(value: int, width: int) -> str:
    if value < 0:
        return f"-{width}'sd{abs(value)}"
    return f"{width}'sd{value}"


def sat_signed(value: int, bits: int) -> int:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return max(lo, min(hi, value))


def qlinear_reference(inputs: list[int], weights: list[list[int]], bias: list[int], shift: int) -> list[int]:
    outputs = []
    for row, brow in zip(weights, bias):
        acc = brow
        for xval, wval in zip(inputs, row):
            acc += xval * wval
        outputs.append(sat_signed(acc >> shift, 16))
    return outputs


def build_artifact(rms_artifact: dict, linear_artifact: dict) -> dict:
    vec = rms_artifact["test_vectors"][0]
    bridge = [sat_signed(value, linear_artifact["input_width"]) for value in vec["expected"]]
    final = qlinear_reference(
        bridge,
        linear_artifact["weights_int8"],
        linear_artifact["bias_int32"],
        linear_artifact["shift"],
    )
    return {
        "source": "generated_slice_composition",
        "ops": [
            {
                "name": "rmsnorm",
                "artifact": "rmsnorm_artifact.json",
                "tensor_name": rms_artifact["tensor_name"],
            },
            {
                "name": "qlinear",
                "artifact": "linear_artifact.json",
                "tensor_name": linear_artifact["tensor_name"],
            },
        ],
        "bridge": {
            "kind": "signed_saturating_cast",
            "from_bits": rms_artifact["output_width"],
            "to_bits": linear_artifact["input_width"],
        },
        "test_vectors": [
            {
                "input": vec["input"],
                "rmsnorm_expected": vec["expected"],
                "bridge_expected": bridge,
                "expected": final,
            }
        ],
    }


def build_ir(rms_ir: dict, linear_ir: dict, artifact: dict) -> dict:
    return {
        "ir_version": 1,
        "op": "composition",
        "name": "rmsnorm_then_qlinear.generated",
        "ops": [
            {
                "id": "rms0",
                "op": "rmsnorm",
                "source_ir": "rmsnorm_ir.json",
                "schedule": rms_ir["schedule"],
                "backend": rms_ir["backend"],
            },
            {
                "id": "linear0",
                "op": "linear",
                "source_ir": "linear_ir.json",
                "schedule": linear_ir["schedule"],
                "backend": linear_ir["backend"],
            },
        ],
        "edges": [
            {
                "from": "rms0.output_vec",
                "to": "linear0.input_vec",
                "adapter": artifact["bridge"],
            }
        ],
        "shape": {
            "input_dim": rms_ir["shape"]["dim"],
            "output_dim": linear_ir["shape"]["out_dim"],
        },
        "numeric": {
            "input": rms_ir["numeric"]["input"],
            "bridge": {
                "dtype": "int",
                "signed": True,
                "bits": artifact["bridge"]["to_bits"],
                "cast": artifact["bridge"]["kind"],
            },
            "output": linear_ir["numeric"]["output"],
        },
        "device_topology": {
            "version": 1,
            "devices": [
                {
                    "id": "chip0",
                    "kind": "logical_single_device",
                    "role": "compute_and_weight_owner",
                }
            ],
            "links": [],
        },
        "placement": {
            "device": "chip0",
            "partition_kind": "full_op",
            "shard": {
                "kind": "none",
                "index": 0,
                "count": 1,
            },
            "input_stream": "local_input_vec",
            "output_stream": "local_output_vec",
            "activation_format": "signed_int",
        },
        "backend": {
            "wrapper": "composed_generated.sv",
            "testbench": "tb_composed_generated.sv",
        },
        "verification": {
            "test_vector_count": len(artifact["test_vectors"]),
            "reference": "composed_artifact.json:test_vectors",
        },
    }


def graph_placement(device: str = "chip0", block: str = "block0") -> dict:
    return {
        "device": device,
        "block": block,
        "partition_kind": "full_op",
        "shard": {
            "kind": "none",
            "index": 0,
            "count": 1,
        },
    }


def build_graph_ir(rms_ir: dict, linear_ir: dict, artifact: dict) -> dict:
    local_transport = {
        "kind": "local",
        "source_device": "chip0",
        "dest_device": "chip0",
        "packet_format": None,
    }
    return {
        "ir_version": 1,
        "op": "graph",
        "name": "smollm2.slice.rmsnorm_qlinear.graph",
        "graph": {
            "inputs": [
                {
                    "id": "hidden_in",
                    "shape": {"dim": rms_ir["shape"]["dim"]},
                    "numeric": rms_ir["numeric"]["input"],
                }
            ],
            "outputs": [
                {
                    "id": "linear_out",
                    "shape": {"dim": linear_ir["shape"]["out_dim"]},
                    "numeric": linear_ir["numeric"]["output"],
                }
            ],
        },
        "nodes": [
            {
                "id": "rms0",
                "op": "rmsnorm",
                "source_ir": "rmsnorm_ir.json",
                "shape": rms_ir["shape"],
                "numeric": rms_ir["numeric"],
                "schedule": rms_ir["schedule"],
                "backend": rms_ir["backend"],
                "placement": graph_placement(),
            },
            {
                "id": "bridge0",
                "op": "adapter",
                "adapter": artifact["bridge"],
                "shape": {"dim": rms_ir["shape"]["dim"]},
                "numeric": {
                    "input": rms_ir["numeric"]["output"],
                    "output": {
                        "dtype": "int",
                        "signed": True,
                        "bits": artifact["bridge"]["to_bits"],
                    },
                },
                "schedule": {
                    "kind": "combinational",
                    "cycles_total": 0,
                },
                "backend": {
                    "kind": "generated_inline_adapter",
                    "function": "sat_to_qlinear_input",
                },
                "placement": graph_placement(),
            },
            {
                "id": "linear0",
                "op": "linear",
                "source_ir": "linear_ir.json",
                "shape": linear_ir["shape"],
                "numeric": linear_ir["numeric"],
                "schedule": linear_ir["schedule"],
                "backend": linear_ir["backend"],
                "placement": graph_placement(),
            },
        ],
        "edges": [
            {
                "id": "e_hidden_in_rms0",
                "from": "graph.hidden_in",
                "to": "rms0.input_vec",
                "shape": {"dim": rms_ir["shape"]["dim"]},
                "numeric": rms_ir["numeric"]["input"],
                "stream": "local_input_vec",
                "transport": local_transport,
            },
            {
                "id": "e_rms0_bridge0",
                "from": "rms0.output_vec",
                "to": "bridge0.input_vec",
                "shape": {"dim": rms_ir["shape"]["dim"]},
                "numeric": rms_ir["numeric"]["output"],
                "stream": "local_hidden_vec",
                "transport": local_transport,
            },
            {
                "id": "e_bridge0_linear0",
                "from": "bridge0.output_vec",
                "to": "linear0.input_vec",
                "shape": {"dim": linear_ir["shape"]["in_dim"]},
                "numeric": {
                    "dtype": "int",
                    "signed": True,
                    "bits": artifact["bridge"]["to_bits"],
                },
                "stream": "local_hidden_vec_q8",
                "transport": local_transport,
            },
            {
                "id": "e_linear0_out",
                "from": "linear0.output_vec",
                "to": "graph.linear_out",
                "shape": {"dim": linear_ir["shape"]["out_dim"]},
                "numeric": linear_ir["numeric"]["output"],
                "stream": "local_output_vec",
                "transport": local_transport,
            },
        ],
        "partitioning": {
            "version": 1,
            "strategy": "single_device_full_graph",
            "default_block_kind": "layer_block",
            "degenerate_single_device": True,
            "blocks": [
                {
                    "id": "block0",
                    "kind": "layer_block",
                    "device": "chip0",
                    "node_ids": ["rms0", "bridge0", "linear0"],
                    "layer_range": {
                        "start": 0,
                        "end": 0,
                        "inclusive": True,
                    },
                    "input_edges": ["e_hidden_in_rms0"],
                    "output_edges": ["e_linear0_out"],
                }
            ],
            "inter_block_edges": [],
            "chip_boundary_policy": {
                "default_edge_transport": "local",
                "packetized_edge_transport": "hidden_state_packet",
                "adapter_location": "producer_block",
            },
        },
        "device_topology": {
            "version": 1,
            "devices": [
                {
                    "id": "chip0",
                    "kind": "logical_single_device",
                    "role": "compute_and_weight_owner",
                }
            ],
            "links": [],
        },
        "placement": {
            "strategy": "single_device_full_graph",
            "default_device": "chip0",
            "partition_kind": "full_op",
        },
        "backend": {
            "wrapper": "composed_generated.sv",
            "testbench": "tb_composed_generated.sv",
        },
        "verification": {
            "test_vector_count": len(artifact["test_vectors"]),
            "reference": "composed_artifact.json:test_vectors",
            "checkpoints": [
                "rmsnorm_expected",
                "bridge_expected",
                "expected",
            ],
        },
    }


def render_wrapper(ir: dict) -> str:
    input_dim = ir["shape"]["input_dim"]
    output_dim = ir["shape"]["output_dim"]
    input_w = ir["numeric"]["input"]["bits"]
    bridge_w = ir["numeric"]["bridge"]["bits"]
    output_w = ir["numeric"]["output"]["bits"]
    bridge_assigns = "\n".join(
        f"    assign qlinear_input_vec[{idx}*QLINEAR_IN_W +: QLINEAR_IN_W] = "
        f"sat_to_qlinear_input(rms_output_vec[{idx}*RMS_OUT_W +: RMS_OUT_W]);"
        for idx in range(input_dim)
    )
    return f"""`timescale 1ns/1ps

module composed_generated #(
    parameter int DIM = {input_dim},
    parameter int OUT_DIM = {output_dim},
    parameter int IN_W = {input_w},
    parameter int RMS_OUT_W = 16,
    parameter int QLINEAR_IN_W = {bridge_w},
    parameter int OUT_W = {output_w}
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    typedef enum logic [1:0] {{
        ST_IDLE,
        ST_RMS,
        ST_LINEAR
    }} state_t;

    state_t state;
    logic rms_start;
    logic rms_busy;
    logic rms_done;
    logic qlinear_start;
    logic qlinear_busy;
    logic qlinear_done;
    logic signed [DIM*RMS_OUT_W-1:0] rms_output_vec;
    logic signed [DIM*QLINEAR_IN_W-1:0] qlinear_input_vec;

    function automatic logic signed [QLINEAR_IN_W-1:0] sat_to_qlinear_input(
        input logic signed [RMS_OUT_W-1:0] value
    );
        logic signed [RMS_OUT_W-1:0] out_max;
        logic signed [RMS_OUT_W-1:0] out_min;
        begin
            out_max = {{{{(RMS_OUT_W-QLINEAR_IN_W+1){{1'b0}}}},
                {{(QLINEAR_IN_W-1){{1'b1}}}}}};
            out_min = {{{{(RMS_OUT_W-QLINEAR_IN_W+1){{1'b1}}}},
                {{(QLINEAR_IN_W-1){{1'b0}}}}}};
            if (value > out_max) begin
                sat_to_qlinear_input = {{1'b0, {{(QLINEAR_IN_W-1){{1'b1}}}}}};
            end else if (value < out_min) begin
                sat_to_qlinear_input = {{1'b1, {{(QLINEAR_IN_W-1){{1'b0}}}}}};
            end else begin
                sat_to_qlinear_input = value[QLINEAR_IN_W-1:0];
            end
        end
    endfunction

{bridge_assigns}

    rmsnorm_generated rms0 (
        .clk(clk),
        .rst(rst),
        .start(rms_start),
        .input_vec(input_vec),
        .busy(rms_busy),
        .done(rms_done),
        .output_vec(rms_output_vec)
    );

    qlinear_generated linear0 (
        .clk(clk),
        .rst(rst),
        .start(qlinear_start),
        .input_vec(qlinear_input_vec),
        .busy(qlinear_busy),
        .done(qlinear_done),
        .output_vec(output_vec)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            rms_start <= 1'b0;
            qlinear_start <= 1'b0;
        end else begin
            done <= 1'b0;
            rms_start <= 1'b0;
            qlinear_start <= 1'b0;

            case (state)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        rms_start <= 1'b1;
                        state <= ST_RMS;
                    end
                end

                ST_RMS: begin
                    busy <= 1'b1 | rms_busy;
                    if (rms_done) begin
                        qlinear_start <= 1'b1;
                        state <= ST_LINEAR;
                    end
                end

                ST_LINEAR: begin
                    busy <= 1'b1 | qlinear_busy;
                    if (qlinear_done) begin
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
    vec = artifact["test_vectors"][0]
    input_w = ir["numeric"]["input"]["bits"]
    output_w = ir["numeric"]["output"]["bits"]
    input_dim = ir["shape"]["input_dim"]
    output_dim = ir["shape"]["output_dim"]
    in_args = ", ".join(sv_int(v, input_w) for v in vec["input"])
    out_args = ", ".join(sv_int(v, output_w) for v in vec["expected"])
    input_task_args = ",\n".join(
        f"        input logic signed [{input_w - 1}:0] x{idx}" for idx in range(input_dim)
    )
    output_task_args = ",\n".join(
        f"        input logic signed [{output_w - 1}:0] y{idx}" for idx in range(output_dim)
    )
    input_assigns = "\n".join(
        f"            input_vec[{idx}*IN_W +: IN_W] = x{idx};" for idx in range(input_dim)
    )
    checks = " || ".join(f"out_at({idx}) !== y{idx}" for idx in range(output_dim))
    output_values = ", ".join(f"out_at({idx})" for idx in range(output_dim))
    expected_values = ", ".join(f"y{idx}" for idx in range(output_dim))
    formats = ",".join(["%0d"] * output_dim)
    return f"""`timescale 1ns/1ps

module tb_composed_generated;
    localparam int DIM = {input_dim};
    localparam int OUT_DIM = {output_dim};
    localparam int IN_W = {input_w};
    localparam int OUT_W = {output_w};

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic signed [DIM*IN_W-1:0] input_vec;
    logic signed [OUT_DIM*OUT_W-1:0] output_vec;

    composed_generated dut (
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
        $dumpfile("build/composed_generated.vcd");
        $dumpvars(0, tb_composed_generated);
        input_vec = '0;
        repeat (2) @(negedge clk);
        rst = 1'b0;

        run_case({in_args}, {out_args});

        $display("PASS");
        $finish;
    end
endmodule
"""


def write_outputs(rms_dir: Path, linear_dir: Path, out_dir: Path) -> None:
    rms_artifact = json.loads((rms_dir / "rmsnorm_artifact.json").read_text())
    rms_ir = json.loads((rms_dir / "rmsnorm_ir.json").read_text())
    linear_artifact = json.loads((linear_dir / "linear_artifact.json").read_text())
    linear_ir = json.loads((linear_dir / "linear_ir.json").read_text())

    if rms_ir["shape"]["dim"] != linear_ir["shape"]["in_dim"]:
        raise SystemExit("RMSNorm output dimension must match qlinear input dimension")
    if rms_ir["schedule"]["kind"] != "serial":
        raise SystemExit("First composed trace expects serial RMSNorm schedule")

    artifact = build_artifact(rms_artifact, linear_artifact)
    ir = build_ir(rms_ir, linear_ir, artifact)
    graph_ir = build_graph_ir(rms_ir, linear_ir, artifact)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "composed_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (out_dir / "composed_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (out_dir / "graph_ir.json").write_text(json.dumps(graph_ir, indent=2) + "\n")
    (out_dir / "composed_generated.sv").write_text(render_wrapper(ir))
    (out_dir / "tb_composed_generated.sv").write_text(render_tb(ir, artifact))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rmsnorm-dir", type=Path, default=Path("generated/smollm2_rmsnorm"))
    parser.add_argument("--linear-dir", type=Path, default=Path("generated/smollm2_linear"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_composed"))
    args = parser.parse_args()

    write_outputs(args.rmsnorm_dir, args.linear_dir, args.out_dir)
    artifact = json.loads((args.out_dir / "composed_artifact.json").read_text())
    vec = artifact["test_vectors"][0]
    print(f"wrote {args.out_dir}")
    print(f"rmsnorm_expected={vec['rmsnorm_expected']}")
    print(f"bridge_expected={vec['bridge_expected']}")
    print(f"expected={vec['expected']}")


if __name__ == "__main__":
    main()
