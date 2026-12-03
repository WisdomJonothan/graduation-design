"""Test whether CMC rank allocation gains come from projection type or layer choice."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np

from fit_cmc_budget import fit, measure
from fit_widths import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = json.loads(args.replay.read_text())
    rows = data["local_replay_rows"]
    uniform = data["uniform_rank_map"]
    budget = data["budget_bf16_bytes"]
    by_type = defaultdict(list)
    for row in rows:
        row["errors"] = {split: {int(rank): error for rank, error in values.items()}
                         for split, values in row["errors"].items()}
        family = row["name"].split(".layers.")[1].split(".", 1)[1]
        by_type[family, row["factor_width"]].append(row["name"])

    results = {}
    for train, test in (("even", "odd"), ("odd", "even")):
        allocation, solver = fit(rows, budget, train)
        direct = measure(rows, allocation, test)
        fixed = measure(rows, uniform, test)
        rng = random.Random(20261202)
        values = []
        for _ in range(100):
            shuffled = {}
            for names in by_type.values():
                choices = [allocation[name] for name in names]
                rng.shuffle(choices)
                shuffled.update(zip(names, choices))
            assert 2 * sum(r["factor_width"] * shuffled[r["name"]] for r in rows) == budget
            values.append(measure(rows, shuffled, test))
        results[test] = {
            "fit_split": train, "solver": solver,
            "uniform_mse": fixed, "fitted_mse": direct,
            "matched_shuffle_mse_median": float(np.median(values)),
            "matched_shuffle_mse_95pct_range": np.quantile(values, [.025, .975]).tolist(),
            "fitted_better_than_shuffles": sum(direct < v for v in values),
        }
        print(test, results[test], flush=True)
    write_json(args.output, {
        "scope": "Held-out visual projection reconstruction. Shuffle within projection type preserves the "
                 "exact byte count and the division of CMC budget between projection families.",
        "budget_bf16_bytes": budget, "shuffles_per_fold": 100, "results": results,
    })


if __name__ == "__main__":
    main()
