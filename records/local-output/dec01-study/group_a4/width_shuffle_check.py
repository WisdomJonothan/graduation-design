"""Reassign the fitted widths among equal-input-width projections, preserving exact cost."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_text(encoding="utf-8"))
    names = data["projection_names"]
    costs = np.array([row["128"] for row in data["costs_in_order"]])
    indices = [np.flatnonzero(costs == c) for c in np.unique(costs)]
    rng = np.random.default_rng(20261202)
    results = {}
    for train, fold in data["folds"].items():
        width = np.array([fold["widths"][n] for n in names])
        test = fold["test_half"]
        errors = np.array([[np.mean([data["measurements"][name][test][m][str(k)] for m in ["image", "text"]])
                            for k in [64, 128, 256]] for name in names])
        draws = []
        for _ in range(10000):
            choices = width.copy()
            for ix in indices:
                choices[ix] = rng.permutation(choices[ix])
            assert np.sum(costs * 128 // choices) == fold["scales_per_token"]
            draws.append(errors[np.arange(len(names)), np.searchsorted([64, 128, 256], choices)].mean())
        results[test] = {"resamples": len(draws), "fitted_test_error": fold["test"]["equal_weight_mean"],
                         "shuffled_error_quantiles_025_50_975": np.quantile(draws, [.025, .5, .975]).tolist(),
                         "shuffles_at_least_as_good": int(np.sum(np.array(draws) <= fold["test"]["equal_weight_mean"]))}
    args.output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
