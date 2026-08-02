#!/usr/bin/env python3
"""Export larger-model memory capacity planning estimates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SCENARIOS = [
    {"id": "8b_4q", "profile": "8b_class", "parameters": 8_000_000_000, "bits_per_weight": 4},
    {"id": "27b_4q", "profile": "27b_class", "parameters": 27_000_000_000, "bits_per_weight": 4},
    {"id": "27b_8q", "profile": "27b_class", "parameters": 27_000_000_000, "bits_per_weight": 8},
]

ARCH_PROFILES = {
    "8b_class": {"layers": 32, "hidden_size": 4096, "activation_bits": 8},
    "27b_class": {"layers": 48, "hidden_size": 5120, "activation_bits": 8},
}

REUSE_FACTORS = [1, 4, 16, 64]
BOARD_BANDWIDTH_MULTIPLIERS = [1, 4, 16]
TARGET_REUSE_FACTOR = 16
TILE_REUSE_SCHEDULES = [
    {"name": "batch_1_sequence_16", "batch_size": 1, "sequence_window_tokens": 16},
    {"name": "batch_4_sequence_4", "batch_size": 4, "sequence_window_tokens": 4},
    {"name": "batch_16_sequence_1", "batch_size": 16, "sequence_window_tokens": 1},
]
DEFAULT_TILE_REUSE_SCHEDULE = "batch_4_sequence_4"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def transfer_time_us(bytes_count: int, bandwidth_gbps: int) -> int:
    return ceil_div(bytes_count * 1_000_000, bandwidth_gbps * 1_000_000_000)


def timing_sensitivity(bytes_per_compute_partition: int, board_bandwidth_gbps: int) -> list[dict]:
    rows = []
    for reuse_factor in REUSE_FACTORS:
        effective_bytes = ceil_div(bytes_per_compute_partition, reuse_factor)
        for bandwidth_multiplier in BOARD_BANDWIDTH_MULTIPLIERS:
            effective_bandwidth = board_bandwidth_gbps * bandwidth_multiplier
            time_us = transfer_time_us(effective_bytes, effective_bandwidth)
            rows.append(
                {
                    "reuse_factor": reuse_factor,
                    "board_bandwidth_multiplier": bandwidth_multiplier,
                    "effective_board_bandwidth_gbps": effective_bandwidth,
                    "effective_weight_bytes_per_token": effective_bytes,
                    "weight_stream_time_us_per_token": time_us,
                    "weight_stream_time_ms_x100": (time_us * 100) // 1000,
                    "estimated_tokens_per_second_x100": (100_000_000 // time_us) if time_us else 0,
                }
            )
    return rows


def tile_reuse_schedules(profile: dict, tile_loads: int, tile_load_time_us: int) -> list[dict]:
    rows = []
    tile_sweep_time_us = tile_loads * tile_load_time_us
    hidden_packet_bytes = ceil_div(profile["hidden_size"] * profile["activation_bits"], 8)
    for schedule in TILE_REUSE_SCHEDULES:
        tokens_per_tile_sweep = schedule["batch_size"] * schedule["sequence_window_tokens"]
        amortized_time_us = ceil_div(tile_sweep_time_us, tokens_per_tile_sweep)
        rows.append(
            {
                **schedule,
                "tokens_per_tile_sweep": tokens_per_tile_sweep,
                "activation_window_bytes": hidden_packet_bytes * tokens_per_tile_sweep,
                "tile_sweep_time_us": tile_sweep_time_us,
                "amortized_weight_stream_time_us_per_token": amortized_time_us,
                "amortized_weight_stream_time_ms_x100": (amortized_time_us * 100) // 1000,
                "estimated_tokens_per_second_x100": (100_000_000 // amortized_time_us) if amortized_time_us else 0,
            }
        )
    return rows


def bram_tile_plan(profile: dict, bytes_per_compute_partition: int, bram_kib: int, board_bandwidth_gbps: int) -> dict:
    tile_bytes = bram_kib * 1024
    tile_loads = ceil_div(bytes_per_compute_partition, tile_bytes)
    tile_load_time_us = transfer_time_us(tile_bytes, board_bandwidth_gbps)
    full_partition_load_time_us = transfer_time_us(bytes_per_compute_partition, board_bandwidth_gbps)
    amortized_time_us = ceil_div(full_partition_load_time_us, TARGET_REUSE_FACTOR)
    schedules = tile_reuse_schedules(profile, tile_loads, tile_load_time_us)
    default_schedule = next(row for row in schedules if row["name"] == DEFAULT_TILE_REUSE_SCHEDULE)
    return {
        "tile_bytes": tile_bytes,
        "tile_kib": bram_kib,
        "tile_loads_per_compute_partition": tile_loads,
        "tile_load_time_us": tile_load_time_us,
        "full_partition_load_time_us": full_partition_load_time_us,
        "tile_sweep_time_us": default_schedule["tile_sweep_time_us"],
        "target_reuse_factor": TARGET_REUSE_FACTOR,
        "amortized_weight_stream_time_us_per_token": amortized_time_us,
        "amortized_weight_stream_time_ms_x100": (amortized_time_us * 100) // 1000,
        "reuse_mechanism": "batch_or_sequence_reuse_over_resident_bram_tiles",
        "default_schedule": default_schedule,
        "schedule_options": schedules,
    }


def partition_plan(
    scenario: dict,
    total_weight_bytes: int,
    board_memory_bytes: int,
    bram_kib: int,
    max_params_per_compute_partition: int,
    board_bandwidth_gbps: int,
    link_bandwidth_gbps: int,
) -> dict:
    profile = ARCH_PROFILES[scenario["profile"]]
    compute_partitions = max(1, ceil_div(scenario["parameters"], max_params_per_compute_partition))
    layers_per_compute_partition = ceil_div(profile["layers"], compute_partitions)
    bytes_per_compute_partition = ceil_div(total_weight_bytes, compute_partitions)
    hidden_packet_bytes = ceil_div(profile["hidden_size"] * profile["activation_bits"], 8)
    hidden_packet_boundaries = max(0, compute_partitions - 1)
    hidden_packet_bytes_per_token = hidden_packet_bytes * hidden_packet_boundaries
    weight_stream_us = transfer_time_us(bytes_per_compute_partition, board_bandwidth_gbps)
    hidden_transfer_us = transfer_time_us(hidden_packet_bytes_per_token, link_bandwidth_gbps) if hidden_packet_bytes_per_token else 0
    return {
        "profile": scenario["profile"],
        "layers": profile["layers"],
        "hidden_size": profile["hidden_size"],
        "activation_bits": profile["activation_bits"],
        "max_params_per_compute_partition": max_params_per_compute_partition,
        "recommended_compute_partitions": compute_partitions,
        "layers_per_compute_partition": layers_per_compute_partition,
        "estimated_weight_bytes_per_compute_partition": bytes_per_compute_partition,
        "fits_board_memory_per_compute_partition": bytes_per_compute_partition <= board_memory_bytes,
        "hidden_packet_bytes_per_boundary_per_token": hidden_packet_bytes,
        "hidden_packet_boundaries": hidden_packet_boundaries,
        "hidden_packet_bytes_per_token": hidden_packet_bytes_per_token,
        "timing_model": {
            "board_memory_bandwidth_gbps_per_compute_partition": board_bandwidth_gbps,
            "inter_partition_link_bandwidth_gbps": link_bandwidth_gbps,
            "weight_stream_time_us_per_token": weight_stream_us,
            "weight_stream_time_ms_x100": (weight_stream_us * 100) // 1000,
            "hidden_packet_transfer_us_per_token": hidden_transfer_us,
            "hidden_packet_transfer_ms_x100": (hidden_transfer_us * 100) // 1000,
            "bottleneck": "board_memory_weight_stream",
            "sensitivity": timing_sensitivity(bytes_per_compute_partition, board_bandwidth_gbps),
        },
        "bram_tile_plan": bram_tile_plan(profile, bytes_per_compute_partition, bram_kib, board_bandwidth_gbps),
    }


def plan_scenario(
    scenario: dict,
    board_memory_gib: int,
    bram_kib: int,
    overhead_percent: int,
    max_params_per_compute_partition: int,
    board_bandwidth_gbps: int,
    link_bandwidth_gbps: int,
) -> dict:
    raw_weight_bytes = ceil_div(scenario["parameters"] * scenario["bits_per_weight"], 8)
    overhead_bytes = (raw_weight_bytes * overhead_percent + 99) // 100
    total_weight_bytes = raw_weight_bytes + overhead_bytes
    board_memory_bytes = board_memory_gib * 1024**3
    bram_bytes = bram_kib * 1024
    board_partitions = ceil_div(total_weight_bytes, board_memory_bytes)
    bram_only_partitions = ceil_div(total_weight_bytes, bram_bytes)
    bytes_per_partition = ceil_div(total_weight_bytes, board_partitions)
    partitions = partition_plan(
        scenario,
        total_weight_bytes,
        board_memory_bytes,
        bram_kib,
        max_params_per_compute_partition,
        board_bandwidth_gbps,
        link_bandwidth_gbps,
    )
    return {
        **scenario,
        "raw_weight_bytes": raw_weight_bytes,
        "overhead_percent": overhead_percent,
        "overhead_bytes": overhead_bytes,
        "total_weight_bytes": total_weight_bytes,
        "total_weight_gib_x100": (total_weight_bytes * 100) // 1024**3,
        "board_memory_gib": board_memory_gib,
        "board_memory_bytes": board_memory_bytes,
        "minimum_board_memory_partitions": board_partitions,
        "estimated_bytes_per_partition": bytes_per_partition,
        "estimated_gib_per_partition_x100": (bytes_per_partition * 100) // 1024**3,
        "bram_kib_per_fpga": bram_kib,
        "bram_only_partitions": bram_only_partitions,
        "storage_tier": "board_memory_required",
        "bram_role": "hot_tile_cache_not_full_weight_store",
        "partition_plan": partitions,
    }


def build_plan(
    board_memory_gib: int,
    bram_kib: int,
    overhead_percent: int,
    max_params_per_compute_partition: int = 8_000_000_000,
    board_bandwidth_gbps: int = 16,
    link_bandwidth_gbps: int = 1,
) -> dict:
    scenarios = [
        plan_scenario(
            item,
            board_memory_gib,
            bram_kib,
            overhead_percent,
            max_params_per_compute_partition,
            board_bandwidth_gbps,
            link_bandwidth_gbps,
        )
        for item in SCENARIOS
    ]
    return {
        "source": "larger_model_capacity_planner",
        "assumptions": {
            "board_memory_gib_per_partition": board_memory_gib,
            "bram_kib_per_fpga_partition": bram_kib,
            "metadata_and_scale_overhead_percent": overhead_percent,
            "max_params_per_compute_partition": max_params_per_compute_partition,
            "board_memory_bandwidth_gbps_per_compute_partition": board_bandwidth_gbps,
            "inter_partition_link_bandwidth_gbps": link_bandwidth_gbps,
            "weights_local_to_compute_partition": True,
            "hidden_state_packets_cross_partitions": True,
            "architecture_profiles": ARCH_PROFILES,
        },
        "scenarios": scenarios,
        "conclusion": {
            "minimum_useful_target": "8b_4q",
            "preferred_target": "27b_4q_or_27b_8q",
            "storage_direction": "board_memory_or_external_memory_for_weights",
            "fpga_bram_direction": "cache_tiles_and_active_working_sets",
            "partition_direction": "layer_or_block_partitions_with_local_weight_storage",
        },
    }


def render_markdown(plan: dict) -> str:
    lines = [
        "# Larger Model Capacity Plan",
        "",
        "Assumptions:",
        f"- board memory per partition: {plan['assumptions']['board_memory_gib_per_partition']} GiB",
        f"- BRAM per FPGA partition: {plan['assumptions']['bram_kib_per_fpga_partition']} KiB",
        f"- metadata/scale overhead: {plan['assumptions']['metadata_and_scale_overhead_percent']}%",
        "- weights remain local to their compute partition",
        "- hidden-state packets cross partitions",
        f"- board memory bandwidth per compute partition: {plan['assumptions']['board_memory_bandwidth_gbps_per_compute_partition']} GB/s",
        f"- inter-partition link bandwidth: {plan['assumptions']['inter_partition_link_bandwidth_gbps']} GB/s",
        "",
        "| Scenario | Weight bytes incl. overhead | GiB | Min board partitions | BRAM-only partitions |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for item in plan["scenarios"]:
        lines.append(
            f"| {item['id']} | {item['total_weight_bytes']} | {item['total_weight_gib_x100'] / 100:.2f} | "
            f"{item['minimum_board_memory_partitions']} | {item['bram_only_partitions']} |"
        )
    lines.extend(
        [
            "",
            "| Scenario | Compute partitions | Layers/partition | Weight GiB/compute partition | Hidden packet bytes/token |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in plan["scenarios"]:
        partition = item["partition_plan"]
        lines.append(
            f"| {item['id']} | {partition['recommended_compute_partitions']} | "
            f"{partition['layers_per_compute_partition']} | "
            f"{(partition['estimated_weight_bytes_per_compute_partition'] * 100) // 1024**3 / 100:.2f} | "
            f"{partition['hidden_packet_bytes_per_token']} |"
        )
    lines.extend(
        [
            "",
            "| Scenario | Weight stream ms/token | Hidden transfer us/token | Timing bottleneck |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for item in plan["scenarios"]:
        timing = item["partition_plan"]["timing_model"]
        lines.append(
            f"| {item['id']} | {timing['weight_stream_time_ms_x100'] / 100:.2f} | "
            f"{timing['hidden_packet_transfer_us_per_token']} | {timing['bottleneck']} |"
        )
    lines.extend(
        [
            "",
            "| Scenario | Reuse | Bandwidth multiplier | Effective GB/s | Weight stream ms/token | Est. tokens/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in plan["scenarios"]:
        for row in item["partition_plan"]["timing_model"]["sensitivity"]:
            if row["reuse_factor"] in {1, 16, 64} and row["board_bandwidth_multiplier"] in {1, 16}:
                lines.append(
                    f"| {item['id']} | {row['reuse_factor']} | {row['board_bandwidth_multiplier']} | "
                    f"{row['effective_board_bandwidth_gbps']} | {row['weight_stream_time_ms_x100'] / 100:.2f} | "
                    f"{row['estimated_tokens_per_second_x100'] / 100:.2f} |"
                )
    lines.extend(
        [
            "",
            "| Scenario | BRAM tile KiB | Tile loads/partition | Tile load us | 16x reuse ms/token |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in plan["scenarios"]:
        tile = item["partition_plan"]["bram_tile_plan"]
        lines.append(
            f"| {item['id']} | {tile['tile_kib']} | {tile['tile_loads_per_compute_partition']} | "
            f"{tile['tile_load_time_us']} | {tile['amortized_weight_stream_time_ms_x100'] / 100:.2f} |"
        )
    lines.extend(
        [
            "",
            "| Scenario | Tile schedule | Batch | Seq window | Tokens/sweep | Activation window bytes | Padded tile ms/token |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in plan["scenarios"]:
        schedule = item["partition_plan"]["bram_tile_plan"]["default_schedule"]
        lines.append(
            f"| {item['id']} | {schedule['name']} | {schedule['batch_size']} | "
            f"{schedule['sequence_window_tokens']} | {schedule['tokens_per_tile_sweep']} | "
            f"{schedule['activation_window_bytes']} | "
            f"{schedule['amortized_weight_stream_time_ms_x100'] / 100:.2f} |"
        )
    lines.extend(
        [
            "",
            "Conclusion:",
            "- full weights do not belong in FPGA BRAM at these scales",
            "- BRAM should be treated as a hot tile/cache tier",
            "- board or external memory must carry partition-local weights",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("generated/capacity_planner"))
    parser.add_argument("--board-memory-gib", type=int, default=16)
    parser.add_argument("--bram-kib", type=int, default=1024)
    parser.add_argument("--overhead-percent", type=int, default=12)
    parser.add_argument("--max-params-per-compute-partition", type=int, default=8_000_000_000)
    parser.add_argument("--board-bandwidth-gbps", type=int, default=16)
    parser.add_argument("--link-bandwidth-gbps", type=int, default=1)
    args = parser.parse_args()
    require(args.board_memory_gib > 0, "board memory must be positive")
    require(args.bram_kib > 0, "BRAM KiB must be positive")
    require(args.overhead_percent >= 0, "overhead percent must be non-negative")
    require(args.max_params_per_compute_partition > 0, "max params per compute partition must be positive")
    require(args.board_bandwidth_gbps > 0, "board bandwidth must be positive")
    require(args.link_bandwidth_gbps > 0, "link bandwidth must be positive")

    plan = build_plan(
        args.board_memory_gib,
        args.bram_kib,
        args.overhead_percent,
        args.max_params_per_compute_partition,
        args.board_bandwidth_gbps,
        args.link_bandwidth_gbps,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "capacity_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (args.out_dir / "capacity_plan.md").write_text(render_markdown(plan))
    print(f"wrote {args.out_dir}")
    for item in plan["scenarios"]:
        print(
            f"{item['id']}: total_gib={item['total_weight_gib_x100'] / 100:.2f} "
            f"board_partitions={item['minimum_board_memory_partitions']} "
            f"bram_only_partitions={item['bram_only_partitions']} "
            f"compute_partitions={item['partition_plan']['recommended_compute_partitions']} "
            f"weight_ms={item['partition_plan']['timing_model']['weight_stream_time_ms_x100'] / 100:.2f}"
        )


if __name__ == "__main__":
    main()
