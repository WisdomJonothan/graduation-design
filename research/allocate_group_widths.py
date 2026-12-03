"""Choose one activation group width per projection under a shared scale budget."""

import argparse
import json
import math
from pathlib import Path

WIDTHS = (64, 128, 256)


def allocate(rows, budget, objective, exact=False):
    """Return an exact minimum-error assignment, breaking ties by scale count."""
    if not rows or len({row["name"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty rows with unique projection names")
    states = {0: (0.0, ())}
    for row in rows:
        dimension = row["in_features"]
        if type(dimension) is not int or dimension <= 0 or dimension % max(WIDTHS):
            raise ValueError(f"Unsupported input dimension for {row['name']}")
        next_states = {}
        for width in WIDTHS:
            stats = row["errors"][str(width)]
            error = (
                (stats["image"] + stats["text"]) / 2
                if objective == "modality_equal"
                else stats[objective]
            )
            if not math.isfinite(error) or error < 0:
                raise ValueError(f"Invalid error for {row['name']}, width {width}")
            for used, (total, path) in states.items():
                cost = used + dimension // width
                if cost <= budget and (cost not in next_states or total + error < next_states[cost][0]):
                    next_states[cost] = (total + error, path + (width,))
        states = next_states
    if not states:
        raise ValueError("Budget cannot fit the widest groups")
    if exact and budget not in states:
        raise ValueError("Requested exact scale budget is infeasible")
    cost = budget if exact else min(states, key=lambda used: (states[used][0], used))
    error, path = states[cost]
    return {
        "objective": objective,
        "budget": budget,
        "scales_per_token": cost,
        "objective_error_sum": error,
        "group_widths": {row["name"]: width for row, width in zip(rows, path)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("errors", type=Path, help="JSON list of named projections and per-width errors")
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, help="Defaults to the uniform-width-128 cost")
    args = parser.parse_args()
    rows = json.loads(args.errors.read_text(encoding="utf-8"))
    budget = args.budget if args.budget is not None else sum(row["in_features"] // 128 for row in rows)
    result = [allocate(rows, budget, objective) for objective in ("pooled", "modality_equal")]
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()

