"""Allocate CMC ranks by projection under the uniform rank-0.05 storage budget."""

import argparse
from collections import Counter
import json
from math import gcd
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
import torch
import torch.nn.functional as F

from cmc_rank_replay import rank_for
from fit_widths import active_scales, checkpoint_scales, energy, load_weight, setup, sha256, write_json
from qwen_vl_layout import projection_shapes


def fit(rows, budget, split):
    unit = gcd(*(2 * row["factor_width"] for row in rows))
    assert budget % unit == 0
    costs, errors, project_ids, ranks = [], [], [], []
    for i, row in enumerate(rows):
        for rank, error in row["errors"][split].items():
            project_ids.append(i)
            ranks.append(rank)
            costs.append(2 * row["factor_width"] * rank // unit)
            errors.append(error)
    columns = np.arange(len(ranks))
    matrix = coo_matrix((np.r_[np.ones(len(ranks)), costs],
                        (np.r_[project_ids, np.full(len(ranks), len(rows))], np.r_[columns, columns])),
                        shape=(len(rows) + 1, len(ranks))).tocsc()
    target = np.r_[np.ones(len(rows)), budget // unit]
    result = milp(errors, constraints=LinearConstraint(matrix, target, target),
                  integrality=np.ones(len(ranks)), bounds=Bounds(0, 1),
                  options={"time_limit": 120.0, "mip_rel_gap": 1e-6})
    if result.x is None:
        raise RuntimeError(f"Infeasible rank allocation: {result.message}")
    picks = np.flatnonzero(result.x > .5)
    if len(picks) != len(rows) or set(project_ids[i] for i in picks) != set(range(len(rows))):
        raise RuntimeError("The rank solver did not return one rank per projection")
    if sum(costs[i] for i in picks) * unit != budget:
        raise RuntimeError("The candidate changed the storage budget")
    rank_map = {rows[project_ids[i]]["name"]: ranks[i] for i in picks}
    return rank_map, {"status": int(result.status), "relative_gap": float(result.mip_gap)}


def measure(rows, rank_map, split):
    return mean(row["errors"][split][rank_map[row["name"]]] for row in rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--scales", type=Path, help="Matching model-specific A8 smoothing checkpoint")
    parser.add_argument("--cmc", type=Path, help="Matching model-specific rank-0.2 CMC bank")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(10)
    grouped, activation, quant_weight = setup(args.root)
    capture = json.loads((args.traces / "capture.json").read_text())
    model = Path(capture["model"])
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    traces = [torch.load(args.traces / f"sample-{i:03}.pt", map_location="cpu", weights_only=True, mmap=True)
              for i in range(capture["samples"])]
    assert len(traces) == 128 and [row["index"] for row in traces] == list(range(len(traces)))
    if args.scales is None:
        scale_path, scales = checkpoint_scales(args.root, 8)
    else:
        scale_path = args.scales.resolve()
        scales = torch.load(scale_path, map_location="cpu", weights_only=True)
    permutations = torch.load(args.mapping, map_location="cpu", weights_only=True)
    assert permutations["metadata"]["scale_sha256"] == sha256(scale_path)
    bank_file = args.cmc.resolve() if args.cmc else args.root / "results/w4a8-work/cmc-rank02.pt"
    bank = torch.load(bank_file, map_location="cpu", weights_only=True, mmap=True)["vision"]
    names = [name for name in capture["projections"] if name in bank]
    shapes = projection_shapes(capture["model_config"])
    expected = {name for name in shapes if not name.endswith(".down_proj")}
    if (set(capture["projections"]) != set(shapes) or set(bank) != expected
            or set(permutations["mappings"]) != set(shapes)):
        raise ValueError("Model, traces, permutations and compensated projections differ")
    ordered_traces = traces[::2] + traces[1::2]
    middle = sum(len(r["image_positions"]) for r in traces[::2])

    rows, uniform = [], {}
    for i, name in enumerate(names, 1):
        w = load_weight(model, index, name, "cpu")
        text, vision = active_scales(scales, name, w)
        w4 = quant_weight(w * text).float()
        left, right = bank[name]["L"].bfloat16(), bank[name]["R"].bfloat16()
        maximum = int(bank[name]["rank"])
        assert maximum == left.shape[1] == right.shape[0]
        baseline = rank_for(w.shape[1], w.shape[0], .05)
        uniform[name] = baseline
        candidates = sorted({max(16, baseline // 2), baseline, min(maximum, 3 * baseline // 2),
                             min(maximum, 2 * baseline), maximum})
        inputs = torch.cat([r["features"][name][:len(r["image_positions"])] for r in ordered_traces])
        z = inputs / vision
        order = permutations["mappings"][name]["image"]
        ref = F.linear(inputs.float(), w.float())
        pred = F.linear(grouped(z, activation, order).float(), w4)
        denominator = [energy(ref[:middle]), energy(ref[middle:])]
        assert min(denominator) > 0
        metrics = {key: {} for key in ("even", "odd", "all")}
        for rank in candidates:
            correction = ((z @ left[:, :rank]) @ right[:rank]).float()
            residual = pred + correction - ref
            numerator = [energy(residual[:middle]), energy(residual[middle:])]
            metrics["even"][rank], metrics["odd"][rank] = (a / b for a, b in zip(numerator, denominator))
            metrics["all"][rank] = sum(numerator) / sum(denominator)
        rows.append({"name": name, "factor_width": sum(w.shape), "errors": metrics})
        if i % 36 == 0:
            print(f"Replayed {i}/{len(names)} CMC projections", flush=True)

    budget = 2 * sum(row["factor_width"] * uniform[row["name"]] for row in rows)
    ranks, sol = fit(rows, budget, "all")
    report = {"budget_bf16_bytes": budget, "rank_map": ranks, "uniform_rank_map": uniform,
              "rank_distribution": Counter(ranks.values()), "solver": sol, "projection_count": len(rows),
              "source": {"cmc": str(bank_file), "cmc_sha256": sha256(bank_file), "scales_sha256": sha256(scale_path),
                         "permutation_sha256": sha256(args.mapping)},
              "scope": "Frozen group64 image ordering and BF16 prefill traces with only CMC ranks changed",
              "heldout": {}, "full_fit": {}, "local_replay_rows": rows}
    for train, test in (("even", "odd"), ("odd", "even"), ("all", "all")):
        candidate, solver = (ranks, sol) if train == "all" else fit(rows, budget, train)
        constant, adapted = (measure(rows, assignment, test) for assignment in (uniform, candidate))
        report["heldout" if test != "all" else "full_fit"][test] = {
            "fit_split": train, "uniform_relative_mse": constant, "adaptive_relative_mse": adapted,
            "relative_change_percent": 100 * (adapted / constant - 1), "solver": solver,
        }
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ("budget_bf16_bytes", "rank_distribution", "heldout", "full_fit")}), flush=True)


if __name__ == "__main__":
    main()
