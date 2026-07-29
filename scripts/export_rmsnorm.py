#!/usr/bin/env python3
"""Export one frozen RMSNorm scale vector into RTL and a checked testbench."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def bf16_to_float(raw: bytes) -> float:
    bits = struct.unpack("<H", raw)[0] << 16
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def scalar_from_raw(dtype: str, raw: bytes) -> float:
    if dtype == "BF16":
        return bf16_to_float(raw)
    if dtype == "F32":
        return struct.unpack("<f", raw)[0]
    if dtype == "F16":
        return float(struct.unpack("<e", raw)[0])
    raise SystemExit(f"Unsupported safetensors dtype for exporter: {dtype}")


def dtype_size(dtype: str) -> int:
    if dtype in {"BF16", "F16"}:
        return 2
    if dtype == "F32":
        return 4
    raise SystemExit(f"Unsupported safetensors dtype for exporter: {dtype}")


def read_safetensors_1d_slice(tensor_path: Path, tensor_name: str, limit: int) -> list[float]:
    with tensor_path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        if tensor_name not in header:
            raise SystemExit(f"Tensor not found in {tensor_path}: {tensor_name}")

        meta = header[tensor_name]
        shape = meta["shape"]
        if len(shape) != 1:
            raise SystemExit(f"Expected a 1D tensor, got shape {shape} for {tensor_name}")

        count = min(limit, shape[0])
        elem_size = dtype_size(meta["dtype"])
        data_start = 8 + header_size + meta["data_offsets"][0]

        values = []
        for idx in range(count):
            handle.seek(data_start + idx * elem_size)
            values.append(scalar_from_raw(meta["dtype"], handle.read(elem_size)))
        return values


def sv_int(value: int, width: int) -> str:
    if value < 0:
        return f"-{width}'sd{abs(value)}"
    return f"{width}'sd{value}"


def rms_power2_shift(values: list[int], eps: int) -> int:
    mean_square = (sum(v * v for v in values) // len(values)) + eps
    msb = 0
    for bit_idx in range(48):
        if mean_square & (1 << bit_idx):
            msb = bit_idx
    return (msb + 1) >> 1


def rmsnorm_reference(inputs: list[int], weights_q8: list[int], eps: int) -> list[int]:
    shift = rms_power2_shift(inputs, eps)
    return [(x * w) >> shift for x, w in zip(inputs, weights_q8)]


def load_hf_artifact(model_dir: Path, tensor_name: str, dim: int) -> dict:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        tensor_path = model_dir / index["weight_map"][tensor_name]
    else:
        tensor_path = model_dir / "model.safetensors"

    weights = [int(round(v * 256.0)) for v in read_safetensors_1d_slice(tensor_path, tensor_name, dim)]
    inputs = [120, -80, 40, -160][: len(weights)]
    eps = 1
    return {
        "source": "hf",
        "model_dir": str(model_dir),
        "tensor_name": tensor_name,
        "dim": len(weights),
        "input_width": 16,
        "weight_width": 16,
        "acc_width": 48,
        "output_width": 16,
        "weight_scale": 1.0 / 256.0,
        "eps": eps,
        "weights_q8": weights,
        "test_vectors": [
            {
                "input": inputs,
                "expected": rmsnorm_reference(inputs, weights, eps),
            }
        ],
    }


def build_ir(artifact: dict, schedule: str) -> dict:
    if schedule == "serial":
        engine = "rtl/rmsnorm_serial_engine.sv"
    elif schedule == "parallel_static":
        engine = "rtl/rmsnorm_engine.sv"
    else:
        raise SystemExit(f"Unsupported RMSNorm schedule: {schedule}")

    return {
        "ir_version": 1,
        "op": "rmsnorm",
        "name": "rmsnorm.generated",
        "source": {
            "kind": artifact["source"],
            "model_dir": artifact.get("model_dir"),
            "tensor_name": artifact["tensor_name"],
        },
        "shape": {"dim": artifact["dim"]},
        "numeric": {
            "input": {"dtype": "int", "signed": True, "bits": artifact["input_width"]},
            "weight": {"dtype": "int", "signed": True, "bits": artifact["weight_width"], "scale": artifact["weight_scale"]},
            "accumulator": {"dtype": "int", "signed": True, "bits": artifact["acc_width"]},
            "output": {"dtype": "int", "signed": True, "bits": artifact["output_width"]},
        },
        "normalization": {
            "kind": "rmsnorm",
            "eps": artifact["eps"],
            "denominator": "power2_mean_square_shift",
        },
        "schedule": {
            "kind": schedule,
            "reduction": "serial" if schedule == "serial" else "parallel",
            "output": "serial" if schedule == "serial" else "parallel",
            "handshake": "start_busy_done" if schedule == "serial" else "start_done",
        },
        "memory": {
            "weight": {
                "layout": "row_major",
                "storage": "generated_case_rom",
                "elements": artifact["dim"],
                "address": ["idx"],
            }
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
            "engine": engine,
            "wrapper": "rmsnorm_generated.sv",
            "testbench": "tb_rmsnorm_generated.sv",
        },
        "verification": {
            "test_vector_count": len(artifact["test_vectors"]),
            "reference": "rmsnorm_artifact.json:test_vectors",
        },
    }


def render_wrapper(ir: dict, artifact: dict) -> str:
    numeric = ir["numeric"]
    schedule = ir["schedule"]["kind"]
    weight_assigns = "\n".join(
        f"    assign weight_vec[{idx}*WEIGHT_W +: WEIGHT_W] = {sv_int(value, numeric['weight']['bits'])};"
        for idx, value in enumerate(artifact["weights_q8"])
    )
    busy_port = "    output logic busy,\n" if schedule == "serial" else ""
    engine_module = "rmsnorm_serial_engine" if schedule == "serial" else "rmsnorm_engine"
    busy_connection = "        .busy(busy),\n" if schedule == "serial" else ""
    return f"""`timescale 1ns/1ps

module rmsnorm_generated #(
    parameter int DIM = {ir["shape"]["dim"]},
    parameter int IN_W = {numeric["input"]["bits"]},
    parameter int WEIGHT_W = {numeric["weight"]["bits"]},
    parameter int OUT_W = {numeric["output"]["bits"]},
    parameter int ACC_W = {numeric["accumulator"]["bits"]},
    parameter int EPS = {ir["normalization"]["eps"]}
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  logic signed [DIM*IN_W-1:0] input_vec,
{busy_port}\
    output logic done,
    output logic signed [DIM*OUT_W-1:0] output_vec
);

    logic signed [DIM*WEIGHT_W-1:0] weight_vec;

{weight_assigns}

    {engine_module} #(
        .DIM(DIM),
        .IN_W(IN_W),
        .WEIGHT_W(WEIGHT_W),
        .OUT_W(OUT_W),
        .ACC_W(ACC_W),
        .EPS(EPS)
    ) engine (
        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
        .weight_vec(weight_vec),
{busy_connection}\
        .done(done),
        .output_vec(output_vec)
    );
endmodule
"""


def render_tb(ir: dict, artifact: dict) -> str:
    schedule = ir["schedule"]["kind"]
    dim = ir["shape"]["dim"]
    in_w = ir["numeric"]["input"]["bits"]
    out_w = ir["numeric"]["output"]["bits"]
    vec = artifact["test_vectors"][0]
    in_args = ", ".join(sv_int(v, in_w) for v in vec["input"])
    out_args = ", ".join(sv_int(v, out_w) for v in vec["expected"])
    input_task_args = ",\n".join(f"        input logic signed [{in_w - 1}:0] x{idx}" for idx in range(dim))
    output_task_args = ",\n".join(f"        input logic signed [{out_w - 1}:0] y{idx}" for idx in range(dim))
    input_assigns = "\n".join(f"            input_vec[{idx}*IN_W +: IN_W] = x{idx};" for idx in range(dim))
    checks = " || ".join(f"out_at({idx}) !== y{idx}" for idx in range(dim))
    output_values = ", ".join(f"out_at({idx})" for idx in range(dim))
    expected_values = ", ".join(f"y{idx}" for idx in range(dim))
    formats = ",".join(["%0d"] * dim)
    busy_decl = "    logic busy;\n" if schedule == "serial" else ""
    busy_connection = "        .busy(busy),\n" if schedule == "serial" else ""
    done_wait = "            wait (busy);\n            wait (done);" if schedule == "serial" else "            wait (done);"
    return f"""`timescale 1ns/1ps

module tb_rmsnorm_generated;
    localparam int DIM = {dim};
    localparam int IN_W = {in_w};
    localparam int OUT_W = {out_w};

    logic clk;
    logic rst = 1'b1;
    logic start = 1'b0;
{busy_decl}\
    logic done;
    logic signed [DIM*IN_W-1:0] input_vec;
    logic signed [DIM*OUT_W-1:0] output_vec;

    rmsnorm_generated dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .input_vec(input_vec),
{busy_connection}\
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
{done_wait}
            @(posedge clk);

            $display("output=({formats})", {output_values});
            if ({checks}) begin
                $display("FAIL expected=({formats})", {expected_values});
                $fatal;
            end
        end
    endtask

    initial begin
        $dumpfile("build/rmsnorm_generated.vcd");
        $dumpvars(0, tb_rmsnorm_generated);
        input_vec = '0;
        repeat (2) @(negedge clk);
        rst = 1'b0;

        run_case({in_args}, {out_args});

        $display("PASS");
        $finish;
    end
endmodule
"""


def write_outputs(artifact: dict, out_dir: Path, schedule: str) -> None:
    ir = build_ir(artifact, schedule)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rmsnorm_artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (out_dir / "rmsnorm_ir.json").write_text(json.dumps(ir, indent=2) + "\n")
    (out_dir / "rmsnorm_generated.sv").write_text(render_wrapper(ir, artifact))
    (out_dir / "tb_rmsnorm_generated.sv").write_text(render_tb(ir, artifact))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/SmolLM2-135M"))
    parser.add_argument("--tensor", default="model.layers.0.input_layernorm.weight")
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("generated/smollm2_rmsnorm"))
    parser.add_argument(
        "--schedule",
        choices=["serial", "parallel_static"],
        default="serial",
        help="RMSNorm backend schedule to emit.",
    )
    args = parser.parse_args()

    artifact = load_hf_artifact(args.model_dir, args.tensor, args.dim)
    write_outputs(artifact, args.out_dir, args.schedule)
    print(f"wrote {args.out_dir}")
    print(f"tensor={artifact['tensor_name']}")
    print(f"dim={artifact['dim']}")
    print(f"schedule={args.schedule}")


if __name__ == "__main__":
    main()
