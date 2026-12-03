"""Allocate a fixed CMC budget using normalized retained whitened residual energy."""

import argparse
import json
from pathlib import Path

import torch

from fit_cmc_budget import fit, measure
from fit_widths import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fitted", type=Path, required=True)
    parser.add_argument("--cmc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    fitted = json.loads(args.fitted.read_text())
    assert fitted["source"]["cmc"] == str(args.cmc.resolve())
    assert fitted["source"]["cmc_sha256"] == sha256(args.cmc)
    bank = torch.load(args.cmc, map_location="cpu", weights_only=True, mmap=True)["vision"]
    local = fitted["local_replay_rows"]
    assert set(bank) == {row["name"] for row in local}
    spectral, maxima = [], []
    for row in local:
        name = row["name"]
        left, right = bank[name]["L"], bank[name]["R"]
        assert int(bank[name]["rank"]) == right.shape[0] == left.shape[1]
        assert left.shape[0] + right.shape[1] == row["factor_width"]
        # Author _low_rank stores R = diag(sigma) @ Vh, and clamps at 65500.
        # Without clipping, row squared norms are the retained sigma squared.
        maxima.append(float(right.abs().max()))
        if maxima[-1] >= 65500:
            raise RuntimeError(f"Clipped R factor at {name}; it cannot identify the original singular values")
        squared = right.double().square().sum(dim=1)
        total = float(squared.sum())
        assert total > 0 and torch.isfinite(squared).all()
        ranks = sorted(int(value) for value in row["errors"]["all"])
        residuals = {rank: float(squared[rank:].sum()) / total for rank in ranks}
        spectral.append({"name": name, "factor_width": row["factor_width"], "errors": {"all": residuals}})
        row["errors"] = {split: {int(rank): error for rank, error in values.items()}
                         for split, values in row["errors"].items()}
    ranks, solver = fit(spectral, fitted["budget_bf16_bytes"], "all")
    assert sum(2 * row["factor_width"] * ranks[row["name"]] for row in spectral) == fitted["budget_bf16_bytes"]
    allocation = {"budget_bf16_bytes": fitted["budget_bf16_bytes"], "rank_map": ranks,
                  "source": fitted["source"], "projection_count": len(spectral), "solver": solver,
                  "strategy": "Minimize equal-projection normalized discarded energy of the retained rank-.2 whitened CMC spectrum",
                  "scope": "Exploratory generic spectral allocation comparator, with no answer labels or A4 replay in its objective",
                  "candidate_ranks_source_sha256": sha256(args.fitted),
                  "spectral_factor_max_abs": max(maxima), "clipped_factors": 0,
                  "spectral_mean_residual": {
                      "uniform": measure(spectral, fitted["uniform_rank_map"], "all"),
                      "a4_replay_fitted": measure(spectral, fitted["rank_map"], "all"),
                      "spectral_fitted": measure(spectral, ranks, "all")},
                  "a4_local_mse_diagnostic": {
                      "uniform": measure(local, fitted["uniform_rank_map"], "all"),
                      "a4_replay_fitted": measure(local, fitted["rank_map"], "all"),
                      "spectral_fitted": measure(local, ranks, "all")},
                  "rank_map_differences_from_a4_fitted": sum(ranks[name] != fitted["rank_map"][name] for name in ranks),
                  "spectral_rows": spectral}
    write_json(args.output, allocation)
    print(json.dumps({key: value for key, value in allocation.items() if key not in ("rank_map", "spectral_rows")}), flush=True)


if __name__ == "__main__":
    main()
