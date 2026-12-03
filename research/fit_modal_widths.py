"""Fit modality-conditioned widths under the same scale budget for each token."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

from allocate_group_widths import WIDTHS, allocate


MODALITIES = ("image", "text")


def down_projection(name):
    return name.endswith(".mlp.down_proj")


def scale_counts(rows, widths):
    return {
        modality: sum(row["in_features"] // widths[modality][row["name"]] for row in rows)
        for modality in MODALITIES
    }


def fit_modal_widths(rows, budget, shared):
    """Use one common map at projections where the author omits the modality mask."""
    fixed = {row["name"]: shared[row["name"]] for row in rows if down_projection(row["name"])}
    fixed_cost = sum(row["in_features"] // fixed[row["name"]] for row in rows if row["name"] in fixed)
    routed = [row for row in rows if row["name"] not in fixed]
    return {
        modality: {
            **fixed,
            **allocate(routed, budget - fixed_cost, modality, exact=True)["group_widths"],
        }
        for modality in MODALITIES
    }


def reconstruction(rows, widths):
    return {
        modality: mean(row["errors"][str(widths[modality][row["name"]])][modality] for row in rows)
        for modality in MODALITIES
    }


def compare(train, test, budget, common=None):
    if common is None:
        common = {
            method: allocate(train, budget, method, exact=True)["group_widths"]
            for method in ("pooled", "modality_equal")
        }
    maps = {method: dict.fromkeys(MODALITIES, widths) for method, widths in common.items()}
    maps["conditional"] = fit_modal_widths(train, budget, common["modality_equal"])
    for width_map in maps.values():
        if scale_counts(train, width_map) != dict.fromkeys(MODALITIES, budget):
            raise ValueError("A width map changed the per-token scale budget")
    scores = {method: reconstruction(test, widths) for method, widths in maps.items()}
    return maps, {
        "relative_mse": scores,
        "conditional_change_percent": {
            method: {
                modality: 100 * (scores["conditional"][modality] / scores[method][modality] - 1)
                for modality in MODALITIES
            }
            for method in common
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="Directory of the frozen common maps and errors")
    parser.add_argument("output", type=Path)
    parser.add_argument("--disjoint", type=Path, help="Optional width error matrices from independent permutation fits")
    args = parser.parse_args()
    width_path = args.fit / "widths.json"
    frozen = json.loads(width_path.read_text(encoding="utf-8"))
    errors = json.loads((args.fit / "errors.json").read_text(encoding="utf-8"))
    budget = frozen["scale_budget"]
    common = {method: frozen["methods"][method] for method in ("pooled", "modality_equal", "uniform128")}
    maps, full = compare(errors["all"], errors["all"], budget, common)
    frozen_hash = hashlib.sha256(width_path.read_bytes()).hexdigest()
    result = {
        "source_width_map_sha256": frozen_hash,
        "scale_budget_per_modality": dict.fromkeys(MODALITIES, budget),
        "permutation": frozen["permutation"],
        "down_projection": "Common modality-equal width independent of token modality",
        "scope": "Projected activation error on BF16 prefill trajectories",
        "modality_specific_widths": maps["conditional"],
        "different_projections_between_modalities": sum(
            maps["conditional"]["image"][name] != maps["conditional"]["text"][name]
            for name in common["modality_equal"]
        ),
        "width_histograms": {modality: Counter(maps["conditional"][modality].values()) for modality in MODALITIES},
        "full_fit": full,
        "heldout_widths_with_frozen_permutation": {
            test: compare(errors[train], errors[test], budget)[1]
            for train, test in (("even", "odd"), ("odd", "even"))
        },
    }
    if args.disjoint is not None:
        replay = json.loads(args.disjoint.read_text(encoding="utf-8"))
        result["heldout_permutation_and_widths"] = {
            "holdout_indices": replay["holdout_indices"],
            "folds": [
                {"fit_indices": fold["fit_indices"], **compare(fold["train"], fold["heldout"], budget)[1]}
                for fold in replay["fits"]
            ],
        }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(json.dumps({key: result[key] for key in ("scale_budget_per_modality", "width_histograms",
                                                  "full_fit", "heldout_widths_with_frozen_permutation")}))


if __name__ == "__main__":
    main()
