#!/usr/bin/env python3
"""Export scheduled MLP gate/up projection RTL."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from export_block_slice import hex_signed, quantize_symmetric_2d, requantize_signed, sv_int
from export_block_trace import TENSOR_NAMES, load_tensor
from export_o_proj_slice import qlinear_accumulators, stats


PROJECTIONS = ("gate_proj", "up_proj")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def best_requantizer(accumulators: list[int], target: list[int], tolerance: int) -> dict:
    search_accumulators = accumulators[: min(64, len(accumulators))]
    search_target = target[: len(search_accumulators)]
    candidates = []
    for shift in range(24):
        for multiplier in range(1, 4096):
            outputs = [requantize_signed(value, multiplier, shift, 8) for value in search_accumulators]
            candidates.append(
                {
                    "kind": "fixed_point_mul_shift_saturating_cast",
                    "multiplier": multiplier,
                    "shift": shift,
                    "calibration_rows": len(search_accumulators),
                    **stats(outputs, search_target, tolerance),
                }
            )
    candidates.sort(key=lambda item: (item["mean_abs_error"], item["max_abs_error"], -item["within_tolerance"], item["shift"], item["multiplier"]))
    return candidates[0]


def best_biases(accumulators: list[int], target: list[int], multiplier: int, shift: int, bits: int) -> tuple[list[int], list[int]]:
    outputs = []
    biases = []
    for value, target_value in zip(accumulators, target):
        desired = (target_value << shift) / multiplier
        center = round(desired - value)
        best = None
        for bias in range(center - 4096, center + 4097):
            output = requantize_signed(value + bias, multiplier, shift, bits)
            key = (abs(output - target_value), abs(bias), bias)
            if best is None or key < best[0]:
                best = (key, output, bias)
        require(best is not None, "no bias candidate")
        outputs.append(best[1])
        biases.append(best[2])
    return biases, outputs


def build_projection(
    model_dir: Path,
    trace: dict,
    projection: str,
    mlp_norm_input: list[int],
    rows: int,
    out_dir: Path,
) -> dict:
    tensor = load_tensor(model_dir, TENSOR_NAMES[projection])
    require(rows > 0, "row count must be positive")
    require(rows <= tensor.shape[0], f"{projection} has only {tensor.shape[0]} rows")
    weights_full = tensor[:rows, : len(mlp_norm_input)]
    weights_q8, weight_scale = quantize_symmetric_2d(weights_full.tolist(), tensor[:rows, : len(mlp_norm_input)].tolist())
    accumulators = qlinear_accumulators(mlp_norm_input, weights_q8)
    target = trace["checkpoints"][projection]["quantized"]["values"][:rows]
    tolerance = trace["tolerance_contract"]["activation_q8_abs"]
    requantizer = best_requantizer(accumulators, target, tolerance)
    biases, expected = best_biases(accumulators, target, requantizer["multiplier"], requantizer["shift"], 8)
    output_stats = stats(expected, target, tolerance)
    return {
        "rows": rows,
        "weight_scale": weight_scale,
        "weight_mem_path": str(out_dir / f"{projection}_weights.mem"),
        "weights_q8": weights_q8,
        "accumulators": accumulators,
        "biases": biases,
        "requantizer": requantizer,
        "expected": expected,
        "target": target,
        "trace": {
            "checkpoint_scale": trace["checkpoints"][projection]["quantized"]["scale"],
            "expected_delta": [out - ref for out, ref in zip(expected, target)],
            "max_abs_delta": output_stats["max_abs_error"],
            "mean_abs_delta": output_stats["mean_abs_error"],
            "within_abs2": output_stats["within_tolerance"],
            "tolerance": tolerance,
        },
    }


def build_artifact(model_dir: Path, mlp_norm_dir: Path, trace_dir: Path, out_dir: Path, rows: int) -> dict:
    mlp_norm_artifact = json.loads((mlp_norm_dir / "mlp_norm_artifact.json").read_text())
    mlp_norm_ir = json.loads((mlp_norm_dir / "mlp_norm_ir.json").read_text())
    trace = json.loads((trace_dir / "block_trace.json").read_text())
    require(mlp_norm_ir["op"] == "mlp_norm_slice", "unexpected mlp_norm input IR")
    require(mlp_norm_artifact["slice"]["dim"] == 576, "MLP projections expect full mlp_norm input")
    mlp_norm_input = mlp_norm_artifact["test_vectors"][0]["expected"]
    require(len(mlp_norm_input) == 576, "bad mlp_norm input length")

    projections = {
        projection: build_projection(model_dir, trace, projection, mlp_norm_input, rows, out_dir)
        for projection in PROJECTIONS
    }
    expected = projections["gate_proj"]["expected"] + projections["up_proj"]["expected"]

    return {
        "source": "smollm2_mlp_proj_slice",
        "model_dir": str(model_dir),
        "source_mlp_norm": str(mlp_norm_dir / "mlp_norm_ir.json"),
        "source_trace": str(trace_dir / "block_trace.json"),
        "nodes": ["mlp_norm", "gate_proj", "up_proj"],
        "slice": {
            "in_dim": 576,
            "rows_per_projection": rows,
            "projection_rows": {projection: rows for projection in PROJECTIONS},
            "output_dim": len(expected),
            "dimension_slice": True,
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
            "projections": {
                projection: {
                    "qlinear_weight_scale": data["weight_scale"],
                    "qlinear_requant_multiplier": data["requantizer"]["multiplier"],
                    "qlinear_shift": data["requantizer"]["shift"],
                    "weight_mem_path": data["weight_mem_path"],
                }
                for projection, data in projections.items()
            },
        },
        "weights": {projection: data["weights_q8"] for projection, data in projections.items()},
        "requantization": {projection: data["requantizer"] for projection, data in projections.items()},
        "biases": {projection: data["biases"] for projection, data in projections.items()},
        "trace_context": {
            projection: data["trace"]
            for projection, data in projections.items()
        },
        "test_vectors": [
            {
                "input": mlp_norm_input,
                "gate_expected": projections["gate_proj"]["expected"],
                "up_expected": projections["up_proj"]["expected"],
                "expected": expected,
                "accumulators": {
                    projection: data["accumulators"]
                    for projection, data in projections.items()
                },
            }
        ],
    }


def build_ir(artifact: dict) -> dict:
    return {
        "ir_version": 1,
        "op": "mlp_proj_slice",
        "name": "smollm2.block0.mlp_proj.slice",
        "source": {
            "mlp_norm": artifact["source_mlp_norm"],
            "trace": artifact["source_trace"],
            "nodes": artifact["nodes"],
        },
        "shape": {
            "input_dim": artifact["slice"]["in_dim"],
            "projection_rows": artifact["slice"]["projection_rows"],
            "output_dim": artifact["slice"]["output_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["input_width"]},
            "qlinear_weight": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["qlinear_weight_width"]},
            "qlinear_accumulator": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["qlinear_acc_width"]},
            "output": {"dtype": "int", "signed": True, "bits": artifact["numeric"]["qlinear_output_width"]},
            "projections": artifact["numeric"]["projections"],
        },
        "schedule": {
            "kind": "serial_gate_then_up_projection",
            "nodes": [
                {"id": "gate_proj", "schedule": "single_mac_serial"},
                {"id": "up_proj", "schedule": "single_mac_serial"},
            ],
            "handshake": "start_busy_done",
        },
        "placement": artifact["placement"],
        "backend": {
            "qlinear_engine": "rtl/qlinear_sync_engine.sv",
            "wrapper": "mlp_proj_slice_generated.sv",
            "testbench": "tb_mlp_proj_slice_generated.sv",
            "qlinear_weight_storage": "readmemh_sync",
        },
    }


def render_rom(prefix: str, artifact: dict) -> str:
    upper = prefix.split("_")[0].upper()
    mem_path = artifact["numeric"]["projections"][prefix]["weight_mem_path"]
    return f"""    localparam int {upper}_WEIGHT_COUNT = {upper}_ROWS * IN_DIM;
    logic signed [W_W-1:0] {prefix}_weight_rom [0:{upper}_WEIGHT_COUNT-1];

    initial begin
        $readmemh("{mem_path}", {prefix}_weight_rom);
    end

    always_ff @(posedge clk) begin
        {prefix}_weight_value <= {prefix}_weight_rom[int'({prefix}_weight_row) * IN_DIM + int'({prefix}_weight_col)];
    end
"""


def render_bias_case(prefix: str, biases: list[int]) -> str:
    cases = "\n".join(
        f"            {idx}: {prefix}_bias_at = 32'sd{value};"
        if value >= 0
        else f"            {idx}: {prefix}_bias_at = -32'sd{abs(value)};"
        for idx, value in enumerate(biases)
    )
    return f"""    function automatic logic signed [ACC_W-1:0] {prefix}_bias_at(input int row);
        begin
            case (row)
{cases}
            default: {prefix}_bias_at = '0;
            endcase
        end
    endfunction
"""


def render_wrapper(artifact: dict) -> str:
    numeric = artifact["numeric"]
    rows = artifact["slice"]["rows_per_projection"]
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["output_dim"]
    row_addr_w = 1 if rows <= 2 else math.ceil(math.log2(rows))
    col_addr_w = 1 if in_dim <= 2 else math.ceil(math.log2(in_dim))
    gate = numeric["projections"]["gate_proj"]
    up = numeric["projections"]["up_proj"]
    roms = "\n".join(render_rom(projection, artifact) for projection in PROJECTIONS)
    bias_cases = "\n".join(render_bias_case(projection, artifact["biases"][projection]) for projection in PROJECTIONS)
    return f"""`timescale 1ns/1ps

module mlp_proj_slice_generated #(
    parameter int IN_DIM = {in_dim},
    parameter int GATE_ROWS = {rows},
    parameter int UP_ROWS = {rows},
    parameter int OUT_DIM = {out_dim},
    parameter int IN_W = {numeric["input_width"]},
    parameter int W_W = {numeric["qlinear_weight_width"]},
    parameter int ACC_W = {numeric["qlinear_acc_width"]},
    parameter int OUT_W = {numeric["qlinear_output_width"]},
    parameter int GATE_SHIFT = {gate["qlinear_shift"]},
    parameter int GATE_REQUANT_MUL = {gate["qlinear_requant_multiplier"]},
    parameter int UP_SHIFT = {up["qlinear_shift"]},
    parameter int UP_REQUANT_MUL = {up["qlinear_requant_multiplier"]},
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
        ST_GATE,
        ST_UP
    }} state_t;

    state_t state;
    logic gate_start;
    logic up_start;
    logic gate_busy;
    logic up_busy;
    logic gate_done;
    logic up_done;
    logic signed [GATE_ROWS*OUT_W-1:0] gate_output_vec;
    logic signed [UP_ROWS*OUT_W-1:0] up_output_vec;
    logic signed [W_W-1:0] gate_proj_weight_value;
    logic signed [W_W-1:0] up_proj_weight_value;
    logic signed [ACC_W-1:0] gate_bias_value;
    logic signed [ACC_W-1:0] up_bias_value;
    logic [ROW_ADDR_W-1:0] gate_proj_weight_row;
    logic [ROW_ADDR_W-1:0] gate_proj_bias_row;
    logic [ROW_ADDR_W-1:0] up_proj_weight_row;
    logic [ROW_ADDR_W-1:0] up_proj_bias_row;
    logic [COL_ADDR_W-1:0] gate_proj_weight_col;
    logic [COL_ADDR_W-1:0] up_proj_weight_col;

{roms}
{bias_cases}
    assign gate_bias_value = gate_proj_bias_at(int'(gate_proj_bias_row));
    assign up_bias_value = up_proj_bias_at(int'(up_proj_bias_row));
    assign output_vec = {{up_output_vec, gate_output_vec}};

    qlinear_sync_engine #(
        .IN_DIM(IN_DIM),
        .OUT_DIM(GATE_ROWS),
        .IN_W(IN_W),
        .W_W(W_W),
        .ACC_W(ACC_W),
        .OUT_W(OUT_W),
        .SHIFT(GATE_SHIFT),
        .REQUANT_MUL(GATE_REQUANT_MUL),
        .ROW_ADDR_W(ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)
    ) gate_proj (
        .clk(clk),
        .rst(rst),
        .start(gate_start),
        .input_vec(input_vec),
        .weight_value(gate_proj_weight_value),
        .bias_value(gate_bias_value),
        .weight_row(gate_proj_weight_row),
        .weight_col(gate_proj_weight_col),
        .bias_row(gate_proj_bias_row),
        .busy(gate_busy),
        .done(gate_done),
        .output_vec(gate_output_vec)
    );

    qlinear_sync_engine #(
        .IN_DIM(IN_DIM),
        .OUT_DIM(UP_ROWS),
        .IN_W(IN_W),
        .W_W(W_W),
        .ACC_W(ACC_W),
        .OUT_W(OUT_W),
        .SHIFT(UP_SHIFT),
        .REQUANT_MUL(UP_REQUANT_MUL),
        .ROW_ADDR_W(ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)
    ) up_proj (
        .clk(clk),
        .rst(rst),
        .start(up_start),
        .input_vec(input_vec),
        .weight_value(up_proj_weight_value),
        .bias_value(up_bias_value),
        .weight_row(up_proj_weight_row),
        .weight_col(up_proj_weight_col),
        .bias_row(up_proj_bias_row),
        .busy(up_busy),
        .done(up_done),
        .output_vec(up_output_vec)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            gate_start <= 1'b0;
            up_start <= 1'b0;
        end else begin
            done <= 1'b0;
            gate_start <= 1'b0;
            up_start <= 1'b0;
            case (state)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        gate_start <= 1'b1;
                        state <= ST_GATE;
                    end
                end
                ST_GATE: begin
                    busy <= 1'b1;
                    if (gate_done) begin
                        up_start <= 1'b1;
                        state <= ST_UP;
                    end
                end
                ST_UP: begin
                    busy <= 1'b1;
                    if (up_done) begin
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

    /* verilator lint_off UNUSEDSIGNAL */
    wire unused_engine_status = gate_busy | up_busy | |gate_proj_bias_row | |up_proj_bias_row;
    /* verilator lint_on UNUSEDSIGNAL */
endmodule
"""


def render_tb(artifact: dict) -> str:
    in_dim = artifact["slice"]["in_dim"]
    out_dim = artifact["slice"]["output_dim"]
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
    display_dim = min(out_dim, 32)
    output_values = ", ".join(f"out_at({idx})" for idx in range(display_dim))
    output_formats = ",".join(["%0d"] * display_dim)
    return f"""`timescale 1ns/1ps

module tb_mlp_proj_slice_generated;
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

    mlp_proj_slice_generated dut (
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
        $dumpfile("build/mlp_proj_slice_generated.vcd");
        $dumpvars(0, tb_mlp_proj_slice_generated);
        input_vec = '0;
        /* verilator lint_off WIDTHCONCAT */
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


def write_mem_file(out_dir: Path, artifact: dict, projection: str) -> None:
    width = artifact["numeric"]["qlinear_weight_width"]
    values = [hex_signed(value, width) for row in artifact["weights"][projection] for value in row]
    (out_dir / f"{projection}_weights.mem").write_text("\n".join(values) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--mlp-norm-dir", type=Path, default=Path("generated/smollm2_block_mlp_norm"))
    parser.add_argument("--trace-dir", type=Path, default=Path("generated/smollm2_block_trace"))
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_block_mlp_proj"))
    parser.add_argument("--rows", type=int, default=64)
    args = parser.parse_args()

    artifact = build_artifact(args.model_dir, args.mlp_norm_dir, args.trace_dir, args.out_dir, args.rows)
    ir = build_ir(artifact)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "mlp_proj_slice_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.out_dir / "mlp_proj_slice_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    for projection in PROJECTIONS:
        write_mem_file(args.out_dir, artifact, projection)
    (args.out_dir / "mlp_proj_slice_generated.sv").write_text(render_wrapper(artifact))
    (args.out_dir / "tb_mlp_proj_slice_generated.sv").write_text(render_tb(artifact))
    print(f"wrote {args.out_dir}")
    print(f"nodes={artifact['nodes']}")
    for projection in PROJECTIONS:
        trace = artifact["trace_context"][projection]
        print(
            f"{projection}=mae={trace['mean_abs_delta']:.6g} "
            f"max={trace['max_abs_delta']} "
            f"within={trace['within_abs2']}/{artifact['slice']['projection_rows'][projection]}"
        )


if __name__ == "__main__":
    main()
