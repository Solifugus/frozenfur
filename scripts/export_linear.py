#!/usr/bin/env python3
"""Export one frozen quantized linear layer into RTL and a checked testbench."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


def quantize_symmetric(values: list[list[float]]) -> tuple[list[list[int]], float]:
    max_abs = max(abs(v) for row in values for v in row)
    scale = max_abs / 127.0 if max_abs else 1.0
    quantized: list[list[int]] = []
    for row in values:
        qrow = []
        for value in row:
            qrow.append(max(-127, min(127, int(round(value / scale)))))
        quantized.append(qrow)
    return quantized, scale


def qlinear_reference(
    inputs: list[int],
    weights: list[list[int]],
    bias: list[int],
    shift: int,
) -> list[int]:
    outputs = []
    for row, brow in zip(weights, bias):
        acc = brow
        for xval, wval in zip(inputs, row):
            acc += xval * wval
        outputs.append(acc >> shift)
    return outputs


def sample_artifact() -> dict:
    float_weights = [
        [0.21, -0.14, 0.07, 0.28],
        [-0.07, 0.35, 0.14, -0.21],
        [0.16, 0.16, -0.32, 0.08],
    ]
    weights, weight_scale = quantize_symmetric(float_weights)
    bias = [16, -8, 4]
    test_inputs = [
        [10, -3, 4, 2],
        [-8, 7, -2, 5],
    ]
    shift = 6
    test_vectors = [
        {
            "input": vec,
            "expected": qlinear_reference(vec, weights, bias, shift),
        }
        for vec in test_inputs
    ]
    return {
        "source": "sample",
        "tensor_name": "sample.layers.0.mlp.down_proj.weight",
        "in_dim": len(weights[0]),
        "out_dim": len(weights),
        "input_width": 8,
        "weight_width": 8,
        "acc_width": 32,
        "output_width": 16,
        "shift": shift,
        "weight_scale": weight_scale,
        "activation_scale": 1.0,
        "weights_int8": weights,
        "bias_int32": bias,
        "test_vectors": test_vectors,
    }


def load_hf_artifact(model_dir: Path, tensor_name: str, row_limit: int, col_limit: int) -> dict:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        rel_path = index["weight_map"][tensor_name]
        tensor_path = model_dir / rel_path
    else:
        tensor_path = model_dir / "model.safetensors"

    sliced = read_safetensors_2d_slice(tensor_path, tensor_name, row_limit, col_limit)

    weights, weight_scale = quantize_symmetric(sliced)
    bias = [0 for _ in weights]
    test_inputs = [[((idx * 17) % 31) - 15 for idx in range(len(weights[0]))]]
    shift = max(0, math.ceil(math.log2(max(1, len(weights[0])))))
    test_vectors = [
        {
            "input": vec,
            "expected": qlinear_reference(vec, weights, bias, shift),
        }
        for vec in test_inputs
    ]
    return {
        "source": "hf",
        "model_dir": str(model_dir),
        "tensor_name": tensor_name,
        "in_dim": len(weights[0]),
        "out_dim": len(weights),
        "input_width": 8,
        "weight_width": 8,
        "acc_width": 32,
        "output_width": 16,
        "shift": shift,
        "weight_scale": weight_scale,
        "activation_scale": 1.0,
        "weights_int8": weights,
        "bias_int32": bias,
        "test_vectors": test_vectors,
    }


def bf16_to_float(raw: bytes) -> float:
    bits = struct.unpack("<H", raw)[0] << 16
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def scalar_from_raw(dtype: str, raw: bytes) -> float:
    if dtype == "BF16":
        return bf16_to_float(raw)
    if dtype == "F32":
        return struct.unpack("<f", raw)[0]
    if dtype == "F16":
        try:
            return float(struct.unpack("<e", raw)[0])
        except struct.error as exc:
            raise SystemExit("This Python build cannot decode float16 safetensors.") from exc
    raise SystemExit(f"Unsupported safetensors dtype for exporter: {dtype}")


def dtype_size(dtype: str) -> int:
    if dtype in {"BF16", "F16"}:
        return 2
    if dtype == "F32":
        return 4
    raise SystemExit(f"Unsupported safetensors dtype for exporter: {dtype}")


def read_safetensors_2d_slice(
    tensor_path: Path,
    tensor_name: str,
    row_limit: int,
    col_limit: int,
) -> list[list[float]]:
    with tensor_path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        if tensor_name not in header:
            raise SystemExit(f"Tensor not found in {tensor_path}: {tensor_name}")

        meta = header[tensor_name]
        shape = meta["shape"]
        if len(shape) != 2:
            raise SystemExit(f"Expected a 2D tensor, got shape {shape} for {tensor_name}")

        rows = min(row_limit, shape[0])
        cols = min(col_limit, shape[1])
        elem_size = dtype_size(meta["dtype"])
        data_start = 8 + header_size + meta["data_offsets"][0]
        row_stride = shape[1] * elem_size

        sliced: list[list[float]] = []
        for row_idx in range(rows):
            row = []
            for col_idx in range(cols):
                offset = data_start + row_idx * row_stride + col_idx * elem_size
                handle.seek(offset)
                row.append(scalar_from_raw(meta["dtype"], handle.read(elem_size)))
            sliced.append(row)
        return sliced


def sv_int(value: int, width: int) -> str:
    if value < 0:
        return f"-{width}'sd{abs(value)}"
    return f"{width}'sd{value}"


def payload_from_artifact(artifact: dict) -> dict:
    return {
        "weights_int8": artifact["weights_int8"],
        "bias_int32": artifact["bias_int32"],
        "test_vectors": artifact["test_vectors"],
    }


def render_model_data(ir: dict, payload: dict) -> str:
    shape = ir["shape"]
    numeric = ir["numeric"]
    requantize = ir["quantization"]["requantize"]
    backend = ir["backend"]
    if backend["engine"] != "rtl/qlinear_engine.sv" or backend["wrapper"] != "qlinear_generated.sv":
        raise SystemExit(f"Unsupported linear backend: {backend}")
    weights = payload["weights_int8"]
    bias = payload["bias_int32"]
    row_addr_w = 1 if shape["out_dim"] <= 2 else math.ceil(math.log2(shape["out_dim"]))
    col_addr_w = 1 if shape["in_dim"] <= 2 else math.ceil(math.log2(shape["in_dim"]))
    case_w = row_addr_w + col_addr_w
    hex_digits = max(1, math.ceil(case_w / 4))
    cases = []
    for row_idx, row in enumerate(weights):
        for col_idx, value in enumerate(row):
            key = (row_idx << col_addr_w) | col_idx
            cases.append(f"            {case_w}'h{key:0{hex_digits}x}: weight_value = {sv_int(value, 8)};")
    bias_cases = [
        f"            {row_addr_w}'d{idx}: bias_value = {sv_int(value, 32)};"
        for idx, value in enumerate(bias)
    ]
    return f"""`timescale 1ns/1ps

module qlinear_generated #(
    parameter int IN_DIM = {shape["in_dim"]},
    parameter int OUT_DIM = {shape["out_dim"]},
    parameter int IN_W = {numeric["input"]["bits"]},
    parameter int W_W = {numeric["weight"]["bits"]},
    parameter int ACC_W = {numeric["accumulator"]["bits"]},
    parameter int OUT_W = {numeric["output"]["bits"]},
    parameter int SHIFT = {requantize["shift"]}
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [IN_DIM*IN_W-1:0] input_vec,
    output logic busy,
    output logic done,
    output logic signed [OUT_DIM*OUT_W-1:0] output_vec
);

    localparam int ROW_ADDR_W = {row_addr_w};
    localparam int COL_ADDR_W = {col_addr_w};

    logic [ROW_ADDR_W-1:0] weight_row;
    logic [COL_ADDR_W-1:0] weight_col;
    logic [ROW_ADDR_W-1:0] bias_row;
    logic signed [W_W-1:0] weight_value;
    logic signed [ACC_W-1:0] bias_value;

    always_comb begin
        case ({{weight_row, weight_col}})
{chr(10).join(cases)}
            default: weight_value = 8'sd0;
        endcase
    end

    always_comb begin
        case (bias_row)
{chr(10).join(bias_cases)}
            default: bias_value = 32'sd0;
        endcase
    end

    qlinear_engine #(
        .IN_DIM(IN_DIM),
        .OUT_DIM(OUT_DIM),
        .IN_W(IN_W),
        .W_W(W_W),
        .ACC_W(ACC_W),
        .OUT_W(OUT_W),
        .SHIFT(SHIFT),
        .ROW_ADDR_W(ROW_ADDR_W),
        .COL_ADDR_W(COL_ADDR_W)
    ) engine (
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


def render_tb(ir: dict, payload: dict) -> str:
    in_dim = ir["shape"]["in_dim"]
    out_dim = ir["shape"]["out_dim"]
    input_width = ir["numeric"]["input"]["bits"]
    output_width = ir["numeric"]["output"]["bits"]
    cases = []
    for vec in payload["test_vectors"]:
        in_args = ", ".join(sv_int(v, input_width) for v in vec["input"])
        out_args = ", ".join(sv_int(v, output_width) for v in vec["expected"])
        cases.append(f"        run_case({in_args}, {out_args});")
    input_task_args = ",\n".join(
        f"        input logic signed [{input_width - 1}:0] x{idx}" for idx in range(in_dim)
    )
    output_task_args = ",\n".join(
        f"        input logic signed [{output_width - 1}:0] y{idx}" for idx in range(out_dim)
    )
    input_assigns = "\n".join(
        f"            input_vec[{idx}*IN_W +: IN_W] = x{idx};" for idx in range(in_dim)
    )
    output_checks = " || ".join(f"out_at({idx}) !== y{idx}" for idx in range(out_dim))
    output_display_args = ", ".join(f"out_at({idx})" for idx in range(out_dim))
    expected_display_args = ", ".join(f"y{idx}" for idx in range(out_dim))
    return f"""`timescale 1ns/1ps

module tb_qlinear_generated;
    localparam int IN_DIM = {in_dim};
    localparam int OUT_DIM = {out_dim};
    localparam int IN_W = {input_width};
    localparam int OUT_W = {output_width};

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic busy;
    logic done;
    logic signed [IN_DIM*IN_W-1:0] input_vec;
    logic signed [OUT_DIM*OUT_W-1:0] output_vec;

    qlinear_generated dut (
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

            $display("output=({','.join(['%0d'] * out_dim)})", {output_display_args});
            if ({output_checks}) begin
                $display("FAIL expected=({','.join(['%0d'] * out_dim)})", {expected_display_args});
                $fatal;
            end
        end
    endtask

    initial begin
        $dumpfile("build/qlinear_generated.vcd");
        $dumpvars(0, tb_qlinear_generated);
        input_vec = '0;
        repeat (2) @(negedge clk);
        rst = 1'b0;

{chr(10).join(cases)}

        $display("PASS");
        $finish;
    end
endmodule
"""


def build_linear_ir(artifact: dict) -> dict:
    weight_count = artifact["in_dim"] * artifact["out_dim"]
    bias_count = artifact["out_dim"]
    return {
        "ir_version": 1,
        "op": "linear",
        "name": "qlinear.generated",
        "source": {
            "kind": artifact["source"],
            "model_dir": artifact.get("model_dir"),
            "tensor_name": artifact["tensor_name"],
        },
        "shape": {
            "in_dim": artifact["in_dim"],
            "out_dim": artifact["out_dim"],
        },
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": artifact["input_width"]},
            "weight": {"dtype": "int", "signed": True, "bits": artifact["weight_width"]},
            "bias": {"dtype": "int", "signed": True, "bits": artifact["acc_width"]},
            "accumulator": {"dtype": "int", "signed": True, "bits": artifact["acc_width"]},
            "output": {"dtype": "int", "signed": True, "bits": artifact["output_width"]},
        },
        "quantization": {
            "scheme": "symmetric_per_tensor",
            "weight_scale": artifact["weight_scale"],
            "activation_scale": artifact["activation_scale"],
            "requantize": {
                "kind": "arithmetic_right_shift",
                "shift": artifact["shift"],
                "saturate": True,
            },
        },
        "schedule": {
            "kind": "single_mac_serial",
            "loop_order": ["out_dim", "in_dim"],
            "cycles_per_output": artifact["in_dim"],
            "cycles_total": weight_count,
        },
        "memory": {
            "weight": {
                "layout": "row_major",
                "storage": "generated_case_rom",
                "elements": weight_count,
                "address": ["row", "col"],
            },
            "bias": {
                "layout": "row_major",
                "storage": "generated_case_rom",
                "elements": bias_count,
                "address": ["row"],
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
            "engine": "rtl/qlinear_engine.sv",
            "wrapper": "qlinear_generated.sv",
            "testbench": "tb_qlinear_generated.sv",
        },
        "verification": {
            "test_vector_count": len(artifact["test_vectors"]),
            "reference": "linear_artifact.json:test_vectors",
        },
    }


def write_outputs(artifact: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    old_model_path = out_dir / "qlinear_model.sv"
    if old_model_path.exists():
        old_model_path.unlink()
    ir = build_linear_ir(artifact)
    payload = payload_from_artifact(artifact)
    (out_dir / "linear_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (out_dir / "linear_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (out_dir / "qlinear_generated.sv").write_text(render_model_data(ir, payload))
    (out_dir / "tb_qlinear_generated.sv").write_text(render_tb(ir, payload))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["sample", "hf"], default="sample")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--tensor", default="model.layers.0.mlp.down_proj.weight")
    parser.add_argument("--row-limit", type=int, default=3)
    parser.add_argument("--col-limit", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("generated/linear"))
    args = parser.parse_args()

    if args.source == "sample":
        artifact = sample_artifact()
    else:
        if args.model_dir is None:
            raise SystemExit("--model-dir is required with --source hf")
        artifact = load_hf_artifact(args.model_dir, args.tensor, args.row_limit, args.col_limit)

    write_outputs(artifact, args.out_dir)
    print(f"wrote {args.out_dir}")
    print(f"tensor={artifact['tensor_name']}")
    print(f"shape={artifact['out_dim']}x{artifact['in_dim']} shift={artifact['shift']}")


if __name__ == "__main__":
    main()
