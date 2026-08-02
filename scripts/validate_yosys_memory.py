#!/usr/bin/env python3
"""Validate that a Yosys stat JSON contains preserved memory cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def module_name_matches(actual: str, expected: str) -> bool:
    return actual == expected or actual.lstrip("\\") == expected.lstrip("\\")


def validate(stat_json: Path, top: str, cell_type: str, min_count: int, max_count: int | None, hierarchical: bool) -> None:
    data = json.loads(stat_json.read_text())
    modules = data.get("modules", {})
    if hierarchical:
        count = max(
            (int(module.get("num_cells_by_type", {}).get(cell_type, 0)) for module in modules.values()),
            default=0,
        )
        require(
            count >= min_count,
            f"design has no module with at least {min_count} {cell_type} cells; max was {count}",
        )
        if max_count is not None:
            require(
                count <= max_count,
                f"design has a module with {count} {cell_type} cells, expected at most {max_count}",
            )
        print(f"validated {stat_json}: design has a module with {count} {cell_type} cells")
        return

    matched = [
        (name, module)
        for name, module in modules.items()
        if module_name_matches(name, top)
    ]
    require(len(matched) == 1, f"expected one top module named {top}, found {len(matched)}")

    module_name, module = matched[0]
    cells = module.get("num_cells_by_type", {})
    count = int(cells.get(cell_type, 0))
    require(
        count >= min_count,
        f"{module_name} has {count} {cell_type} cells, expected at least {min_count}",
    )
    if max_count is not None:
        require(
            count <= max_count,
            f"{module_name} has {count} {cell_type} cells, expected at most {max_count}",
        )
    print(f"validated {stat_json}: {module_name} has {count} {cell_type} cells")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stat_json", type=Path)
    parser.add_argument("--top", required=True)
    parser.add_argument("--cell-type", default="$mem_v2")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--max-count", type=int)
    parser.add_argument("--hierarchical", action="store_true")
    args = parser.parse_args()
    validate(args.stat_json, args.top, args.cell_type, args.min_count, args.max_count, args.hierarchical)


if __name__ == "__main__":
    main()
