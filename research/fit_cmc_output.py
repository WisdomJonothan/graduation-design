"""Compare residual-target and weight-only CMC on held-out calibration traces."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from cmc_rank_replay import rank_for
from fit_widths import active_scales, checkpoint_scales, energy, load_weight, setup, sha256, write_json


def reduced_rank_ridge(z, target, rank, ridge):
    """Solve rank-constrained ridge regression in the token-space eigensystem."""
    gram = z @ z.T
    values, vectors = torch.linalg.eigh(gram)
    eigen_floor = values[-1] * max(z.shape) * torch.finfo(z.dtype).eps
    keep = values > eigen_floor
    values, vectors = values[keep], vectors[:, keep]
    ridge_scale = ridge * gram.diagonal().mean()
    reduced = (values / (values + ridge_scale)).sqrt()[:, None] * (vectors.T @ target)
    _, left_basis = torch.linalg.eigh(reduced @ reduced.T)
    directions = left_basis[:, -rank:].flip(1)
    inverse = (values * (values + ridge_scale)).rsqrt()
    left = z.T @ (vectors @ (inverse[:, None] * directions))
    right = directions.T @ reduced
    return left, right


def cast_factors(left, right):
    return tuple(t.clamp(-65500, 65500).bfloat16() for t in (left, right))


def correction(z, factors):
    left, right = factors
    return ((z @ left) @ right).float()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--checkpoint-bits", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    torch.set_num_threads(10)
    grouped, act, quant_weight = setup(args.root)
    capture = json.loads((args.traces / "capture.json").read_text())
    model = Path(capture["model"])
    weight_index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    traces = [torch.load(args.traces / f"sample-{i:03}.pt", mmap=True, map_location="cpu", weights_only=True)
              for i in range(capture["samples"])]
    scale_path, scales = checkpoint_scales(args.root, args.checkpoint_bits)
    cmc_path = args.root / f"results/w4a{args.checkpoint_bits}-work/cmc-rank02.pt"
    factors = torch.load(cmc_path, map_location="cpu", mmap=True, weights_only=True)["vision"]
    window = [n for n in capture["projections"] if n in factors
              and int(n.split(".layers.")[1].split(".")[0]) < args.layers]
    assert len(window) == 6 * args.layers
    ridge, ratio = .01, .05
    results = []
    for name in window:
        w = load_weight(model, weight_index, name, "cpu")
        text_scale, vis_scale = active_scales(scales, name, w)
        w4 = quant_weight(w * text_scale).float()
        branches = []
        for fold in (0, 1):
            x = torch.cat([r["features"][name][:len(r["image_positions"])] for r in traces[fold::2]])
            z = x / vis_scale
            y = F.linear(x.float(), w.float())
            unquantized = F.linear(z.float(), w4)
            grouped_pred = F.linear(grouped(z, act, group=64).float(), w4)
            branches.append((z, y, unquantized, grouped_pred))
        rank = rank_for(w.shape[1], w.shape[0], ratio)
        old = (factors[name]["L"][:, :rank].bfloat16(), factors[name]["R"][:rank].bfloat16())
        measurements = []
        for train in (0, 1):
            z, y, clean_act, quant_act = branches[train]
            z_val, y_val, _, quant_val = branches[1 - train]
            beta = z.double()
            weight_only = cast_factors(*reduced_rank_ridge(beta, (y - clean_act).double(), rank, ridge))
            quant_residual = cast_factors(*reduced_rank_ridge(beta, (y - quant_act).double(), rank, ridge))
            values = {"zero_cmc": quant_val, "author_prefix": quant_val + correction(z_val, old),
                      "refit_weight_only": quant_val + correction(z_val, weight_only),
                      "refit_quant_residual": quant_val + correction(z_val, quant_residual)}
            norm = energy(y_val)
            measurements.append({key: energy(out - y_val) / norm for key, out in values.items()})
        results.append({"projection": name, "rank": rank, "fold_errors": measurements})
        print(name, flush=True)
    summary = {key: [median(r["fold_errors"][fold][key] for r in results) for fold in (0, 1)]
               for key in results[0]["fold_errors"][0]}
    write_json(args.output, {"scope": "Contiguous G64, matched image activations. "
                             "Two-fold held-out projection error; no in-model evaluation.",
                             "scales_sha256": sha256(scale_path), "cmc": str(cmc_path),
                             "checkpoint_calibration_bits": args.checkpoint_bits,
                             "ratio": ratio, "ridge_times_average_row_energy": ridge,
                             "median_error_by_heldout_fold": summary, "rows": results})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
