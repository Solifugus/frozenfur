#!/usr/bin/env python3
"""Validate the generated SmolLM2 block aggregate contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_block_aggregate import BLOCK_NODES, STAGES
from export_o_proj_slice import stats


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def validate(out_dir: Path) -> None:
    artifact = json.loads((out_dir / "block_aggregate_artifact.json").read_text())
    ir = json.loads((out_dir / "block_aggregate_ir.json").read_text())
    require(ir["ir_version"] == 1, "unsupported block aggregate IR version")
    require(ir["op"] == "smollm2_block_aggregate", "unexpected aggregate op")
    require(artifact["source"] == "smollm2_block_aggregate", "unexpected artifact source")
    require(artifact["nodes"] == BLOCK_NODES, "block node order mismatch")
    require(ir["source"]["nodes"] == artifact["nodes"], "IR node order mismatch")
    require(ir["backend"]["wrapper"] == "smollm2_block_generated.sv", "unexpected wrapper")
    require(ir["backend"]["testbench"] == "tb_smollm2_block_generated.sv", "unexpected testbench")
    require(ir["schedule"]["kind"] == "staged_generated_contract", "unexpected schedule")

    expected_stage_ids = [stage_id for stage_id, *_ in STAGES]
    stage_ids = [stage["id"] for stage in artifact["stages"]]
    require(stage_ids == expected_stage_ids, "stage order mismatch")
    require([stage["id"] for stage in ir["schedule"]["stages"]] == expected_stage_ids, "IR stage order mismatch")
    for stage, (_, _, _, expected_op) in zip(artifact["stages"], STAGES):
        require(stage["op"] == expected_op, f"bad stage op for {stage['id']}")
        require(Path(stage["ir"]).exists(), f"missing stage IR for {stage['id']}")
        require(Path(stage["artifact"]).exists(), f"missing stage artifact for {stage['id']}")
        require(stage["placement"]["partition_kind"] == "layer_block", f"bad placement for {stage['id']}")

    require(artifact["partitioning"]["strategy"] == "two_block_layer_pipeline", "bad partition strategy")
    require(len(artifact["partitioning"]["blocks"]) == 2, "expected two layer blocks")
    require(artifact["slice"]["input_dim"] == 576, "bad input dim")
    require(artifact["slice"]["output_dim"] == 576, "bad output dim")
    require(artifact["slice"]["dimension_slice"] is False, "aggregate should be full hidden width")
    require(ir["shape"]["input_dim"] == artifact["slice"]["input_dim"], "IR input dim mismatch")
    require(ir["shape"]["output_dim"] == artifact["slice"]["output_dim"], "IR output dim mismatch")

    numeric = artifact["numeric"]
    require(numeric["input_width"] == 8, "bad input width")
    require(numeric["output_width"] == 8, "bad output width")
    vec = artifact["test_vectors"][0]
    require(len(vec["hidden_input"]) == artifact["slice"]["input_dim"], "hidden input length mismatch")
    require(len(vec["expected"]) == artifact["slice"]["output_dim"], "expected output length mismatch")

    trace = artifact["trace_context"]
    target = trace["hidden_out_checkpoint_q8"]
    require(len(target) == artifact["slice"]["output_dim"], "trace target length mismatch")
    require(trace["hidden_out_expected_delta"] == [out - ref for out, ref in zip(vec["expected"], target)], "hidden_out delta mismatch")
    expected_stats = stats(vec["expected"], target, trace["hidden_out_tolerance"])
    require(trace["hidden_out_max_abs_delta"] == expected_stats["max_abs_error"], "hidden_out max mismatch")
    require(trace["hidden_out_mean_abs_delta"] == expected_stats["mean_abs_error"], "hidden_out mean mismatch")
    require(trace["hidden_out_within_tolerance"] == expected_stats["within_tolerance"], "hidden_out tolerance mismatch")
    require(trace["hidden_out_max_abs_delta"] <= trace["hidden_out_tolerance"], "hidden_out exceeds final tolerance")
    print(f"validated {out_dir / 'block_aggregate_ir.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
