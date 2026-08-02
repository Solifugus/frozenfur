#!/usr/bin/env python3
"""Validate larger-model capacity planning estimates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_capacity_planner import build_plan


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def sensitivity_lookup(scenario: dict, reuse_factor: int, bandwidth_multiplier: int) -> dict:
    for row in scenario["partition_plan"]["timing_model"]["sensitivity"]:
        if row["reuse_factor"] == reuse_factor and row["board_bandwidth_multiplier"] == bandwidth_multiplier:
            return row
    raise SystemExit(f"missing sensitivity row reuse={reuse_factor} bandwidth={bandwidth_multiplier}")


def tile_schedule_lookup(scenario: dict, name: str) -> dict:
    for row in scenario["partition_plan"]["bram_tile_plan"]["schedule_options"]:
        if row["name"] == name:
            return row
    raise SystemExit(f"missing tile schedule {name}")


def validate(out_dir: Path) -> None:
    plan = json.loads((out_dir / "capacity_plan.json").read_text())
    expected = build_plan(board_memory_gib=16, bram_kib=1024, overhead_percent=12)
    require(plan == expected, "capacity plan does not match default expected plan")
    require((out_dir / "capacity_plan.md").exists(), "missing markdown report")

    scenarios = {item["id"]: item for item in plan["scenarios"]}
    require(set(scenarios) == {"8b_4q", "27b_4q", "27b_8q"}, "bad scenario set")
    require(scenarios["8b_4q"]["total_weight_bytes"] == 4_480_000_000, "bad 8B 4Q bytes")
    require(scenarios["27b_4q"]["total_weight_bytes"] == 15_120_000_000, "bad 27B 4Q bytes")
    require(scenarios["27b_8q"]["total_weight_bytes"] == 30_240_000_000, "bad 27B 8Q bytes")
    require(scenarios["8b_4q"]["minimum_board_memory_partitions"] == 1, "bad 8B 4Q board partitions")
    require(scenarios["27b_4q"]["minimum_board_memory_partitions"] == 1, "bad 27B 4Q board partitions")
    require(scenarios["27b_8q"]["minimum_board_memory_partitions"] == 2, "bad 27B 8Q board partitions")
    require(scenarios["8b_4q"]["bram_only_partitions"] == 4273, "bad 8B 4Q BRAM partitions")
    require(scenarios["27b_4q"]["bram_only_partitions"] == 14420, "bad 27B 4Q BRAM partitions")
    require(scenarios["27b_8q"]["bram_only_partitions"] == 28840, "bad 27B 8Q BRAM partitions")
    require(scenarios["8b_4q"]["partition_plan"]["recommended_compute_partitions"] == 1, "bad 8B 4Q compute partitions")
    require(scenarios["8b_4q"]["partition_plan"]["layers_per_compute_partition"] == 32, "bad 8B layers per partition")
    require(scenarios["8b_4q"]["partition_plan"]["hidden_packet_bytes_per_token"] == 0, "bad 8B hidden packet bytes")
    require(scenarios["27b_4q"]["partition_plan"]["recommended_compute_partitions"] == 4, "bad 27B 4Q compute partitions")
    require(scenarios["27b_4q"]["partition_plan"]["layers_per_compute_partition"] == 12, "bad 27B 4Q layers per partition")
    require(scenarios["27b_4q"]["partition_plan"]["estimated_weight_bytes_per_compute_partition"] == 3_780_000_000, "bad 27B 4Q bytes per compute partition")
    require(scenarios["27b_4q"]["partition_plan"]["hidden_packet_bytes_per_token"] == 15_360, "bad 27B 4Q hidden packet bytes")
    require(scenarios["27b_8q"]["partition_plan"]["recommended_compute_partitions"] == 4, "bad 27B 8Q compute partitions")
    require(scenarios["27b_8q"]["partition_plan"]["estimated_weight_bytes_per_compute_partition"] == 7_560_000_000, "bad 27B 8Q bytes per compute partition")
    require(scenarios["27b_8q"]["partition_plan"]["hidden_packet_bytes_per_token"] == 15_360, "bad 27B 8Q hidden packet bytes")
    require(all(item["partition_plan"]["fits_board_memory_per_compute_partition"] for item in scenarios.values()), "partition exceeds board memory")
    require(scenarios["8b_4q"]["partition_plan"]["timing_model"]["weight_stream_time_ms_x100"] == 28_000, "bad 8B 4Q weight stream time")
    require(scenarios["27b_4q"]["partition_plan"]["timing_model"]["weight_stream_time_ms_x100"] == 23_625, "bad 27B 4Q weight stream time")
    require(scenarios["27b_8q"]["partition_plan"]["timing_model"]["weight_stream_time_ms_x100"] == 47_250, "bad 27B 8Q weight stream time")
    require(scenarios["27b_4q"]["partition_plan"]["timing_model"]["hidden_packet_transfer_us_per_token"] == 16, "bad 27B 4Q hidden transfer time")
    require(scenarios["27b_8q"]["partition_plan"]["timing_model"]["hidden_packet_transfer_us_per_token"] == 16, "bad 27B 8Q hidden transfer time")
    require(all(item["partition_plan"]["timing_model"]["bottleneck"] == "board_memory_weight_stream" for item in scenarios.values()), "bad timing bottleneck")
    require(sensitivity_lookup(scenarios["27b_4q"], 1, 1)["weight_stream_time_ms_x100"] == 23_625, "bad 27B 4Q sensitivity baseline")
    require(sensitivity_lookup(scenarios["27b_4q"], 16, 1)["weight_stream_time_ms_x100"] == 1_476, "bad 27B 4Q reuse sensitivity")
    require(sensitivity_lookup(scenarios["27b_4q"], 64, 16)["weight_stream_time_ms_x100"] == 23, "bad 27B 4Q reuse+bandwidth sensitivity")
    require(sensitivity_lookup(scenarios["27b_8q"], 64, 16)["weight_stream_time_ms_x100"] == 46, "bad 27B 8Q reuse+bandwidth sensitivity")
    require(sensitivity_lookup(scenarios["8b_4q"], 64, 16)["estimated_tokens_per_second_x100"] == 364_963, "bad 8B 4Q sensitivity token rate")
    require(scenarios["8b_4q"]["partition_plan"]["bram_tile_plan"]["tile_loads_per_compute_partition"] == 4273, "bad 8B tile loads")
    require(scenarios["27b_4q"]["partition_plan"]["bram_tile_plan"]["tile_loads_per_compute_partition"] == 3605, "bad 27B 4Q tile loads")
    require(scenarios["27b_8q"]["partition_plan"]["bram_tile_plan"]["tile_loads_per_compute_partition"] == 7210, "bad 27B 8Q tile loads")
    require(scenarios["27b_4q"]["partition_plan"]["bram_tile_plan"]["tile_load_time_us"] == 66, "bad 27B 4Q tile load time")
    require(scenarios["27b_4q"]["partition_plan"]["bram_tile_plan"]["amortized_weight_stream_time_ms_x100"] == 1_476, "bad 27B 4Q tile amortized time")
    require(scenarios["27b_8q"]["partition_plan"]["bram_tile_plan"]["amortized_weight_stream_time_ms_x100"] == 2_953, "bad 27B 8Q tile amortized time")
    require(scenarios["8b_4q"]["partition_plan"]["bram_tile_plan"]["default_schedule"]["name"] == "batch_4_sequence_4", "bad 8B tile default schedule")
    require(scenarios["8b_4q"]["partition_plan"]["bram_tile_plan"]["default_schedule"]["activation_window_bytes"] == 65_536, "bad 8B tile activation window")
    require(scenarios["8b_4q"]["partition_plan"]["bram_tile_plan"]["default_schedule"]["amortized_weight_stream_time_ms_x100"] == 1_762, "bad 8B padded tile schedule time")
    require(scenarios["27b_4q"]["partition_plan"]["bram_tile_plan"]["tile_sweep_time_us"] == 237_930, "bad 27B 4Q tile sweep time")
    require(scenarios["27b_4q"]["partition_plan"]["bram_tile_plan"]["default_schedule"]["tokens_per_tile_sweep"] == 16, "bad 27B 4Q tile tokens per sweep")
    require(scenarios["27b_4q"]["partition_plan"]["bram_tile_plan"]["default_schedule"]["activation_window_bytes"] == 81_920, "bad 27B 4Q tile activation window")
    require(scenarios["27b_4q"]["partition_plan"]["bram_tile_plan"]["default_schedule"]["amortized_weight_stream_time_ms_x100"] == 1_487, "bad 27B 4Q padded tile schedule time")
    require(scenarios["27b_8q"]["partition_plan"]["bram_tile_plan"]["tile_sweep_time_us"] == 475_860, "bad 27B 8Q tile sweep time")
    require(scenarios["27b_8q"]["partition_plan"]["bram_tile_plan"]["default_schedule"]["amortized_weight_stream_time_ms_x100"] == 2_974, "bad 27B 8Q padded tile schedule time")
    require(tile_schedule_lookup(scenarios["27b_4q"], "batch_1_sequence_16")["tokens_per_tile_sweep"] == 16, "bad sequence-window tile schedule")
    require(tile_schedule_lookup(scenarios["27b_4q"], "batch_16_sequence_1")["tokens_per_tile_sweep"] == 16, "bad batch tile schedule")
    require(plan["conclusion"]["storage_direction"] == "board_memory_or_external_memory_for_weights", "bad storage conclusion")
    print(f"validated {out_dir / 'capacity_plan.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    validate(args.out_dir)


if __name__ == "__main__":
    main()
