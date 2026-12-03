"""Fit fixed-budget group widths from first-answer-token sensitivity estimates."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from allocate_group_widths import WIDTHS, allocate
from fit_widths import active_scales, checkpoint_scales, energy, load_weight, setup, sha256, write_json


def add(rows, weights):
    return float(rows.double() @ weights)


def candidate_maps(fit, heldout, budget):
    metrics = ("pooled_mse", "direction", "norm_only")
    allocations = {"uniform128": {row["name"]: 128 for row in fit}}
    for metric in metrics:
        scalar = [{"name": row["name"], "in_features": row["in_features"],
                   "errors": {w: {"pooled": vals[metric]} for w, vals in row["errors"].items()}} for row in fit]
        allocations[metric] = allocate(scalar, budget, "pooled", exact=True)["group_widths"]
    summary = {}
    for name, assignment in allocations.items():
        assert sum(row["in_features"] // assignment[row["name"]] for row in fit) == budget
        summary[name] = {k: sum(r["errors"][str(assignment[r["name"]])][k] for r in heldout) for k in metrics}
    return allocations, summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--gradients", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(12)
    grouped, act, weight_quantizer = setup(args.root)
    capture = json.loads((args.traces / "capture.json").read_text())
    model = Path(capture["model"])
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    before = torch.load(capture["cache"], weights_only=False, map_location="cpu", mmap=True)
    scale_path, scales = checkpoint_scales(args.root, 8)
    permutations = torch.load(args.mapping, map_location="cpu", weights_only=True)
    assert permutations["metadata"]["scale_sha256"] == sha256(scale_path)
    permutations = permutations["mappings"]
    tokens = capture["model_config"]["image_token_id"]

    identifiers = range(0, 128, 4)
    splits = {"fit": [], "heldout": []}
    for idx in identifiers:
        trace = torch.load(args.traces / f"sample-{idx:03}.pt", weights_only=True, map_location="cpu", mmap=True)
        grad = torch.load(args.gradients / f"grad-{idx:03}.pt", weights_only=True, map_location="cpu", mmap=True)
        i, t = len(trace["image_positions"]), len(trace["text_positions"])
        assert torch.equal(grad["image_positions"], trace["image_positions"])
        assert torch.equal(grad["text_positions"], trace["text_positions"])
        ids = before[idx]["input_ids"][0]
        live = before[idx].get("attention_mask", torch.ones_like(before[idx]["input_ids"]))[0].bool()
        counts = [int(((ids == tokens) & live).sum()), int(((ids != tokens) & live).sum())]
        row_weights = (torch.full((i,), counts[0]/i, dtype=torch.float64),
                       torch.full((t,), counts[1]/t, dtype=torch.float64))
        assert grad["dtype"] == "torch.float32" and grad["device"] == "cpu"
        splits["heldout" if idx % 16 == 12 else "fit"].append((idx, i, trace["features"], grad["gradients"], row_weights))

    outcomes = {"fit": [], "heldout": []}
    for number, name in enumerate(capture["projections"], 1):
        weight = load_weight(model, weight_map, name, "cpu")
        text, visual = active_scales(scales, name, weight)
        qweight = weight_quantizer(weight * text).float()
        permutation = permutations[name]["text"]
        inverse = torch.argsort(permutation)
        for split, pairs in splits.items():
            z_parts, g_parts, weight_parts = [], [], []
            for _, cut, features, gradient, row_weights in pairs:
                z_parts.extend((features[name][:cut] / visual, features[name][cut:] / text))
                g_parts.extend((gradient[name][:cut], gradient[name][cut:]))
                weight_parts.extend(row_weights)
            z = torch.cat(z_parts)
            g, weight_rows = torch.cat(g_parts), torch.cat(weight_parts)
            zf = z.float()
            projection_energy = energy(F.linear(zf, qweight), weight_rows)
            g2 = g.square().sum(dim=-1)
            errors = {}
            for width in WIDTHS:
                quantized = grouped(z, act, permutation, group=width, inverse=inverse)
                residual = F.linear(quantized.float() - zf, qweight)
                errors[str(width)] = {"pooled_mse": energy(residual, weight_rows) / projection_energy,
                                     "direction": add((g * residual).sum(dim=-1).square(), weight_rows),
                                     "norm_only": add(g2 * residual.square().mean(dim=-1), weight_rows)}
            outcomes[split].append({"name": name, "in_features": weight.shape[1], "errors": errors})
        if number % 28 == 0:
            print("sensitivity replay", number, len(capture["projections"]), flush=True)
    budget = sum(row["in_features"] // 128 for row in outcomes["fit"])
    assert budget == 6552
    variants, measured = candidate_maps(outcomes["fit"], outcomes["heldout"], budget)
    report = {"scope": "First-token Fisher VJP under the CPU FP32 teacher; scoring BF16 activation quantization "
                        "on candidate widths, with no task annotations or model evaluation.",
               "calibration_indices": {k: [r[0] for r in v] for k, v in splits.items()},
               "reference_dtype": "FP32 teacher gradients and BF16 saved activation inputs",
               "scale_budget": budget, "widths": variants, "heldout_error_sums": measured,
               "width_difference_vs_mse": {name: sum(widths[k] != variants["pooled_mse"][k] for k in widths)
                                           for name, widths in variants.items()}}
    write_json(args.output, report)
    print(json.dumps(measured, indent=2), flush=True)


if __name__ == "__main__":
    main()
