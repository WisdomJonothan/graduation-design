"""Check group-width stability when text ordering and widths are fitted on disjoint subsets."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean

import torch
import torch.nn.functional as F

from allocate_group_widths import WIDTHS, allocate
from fit_widths import active_scales, checkpoint_scales, energy, load_weight, setup, write_json


def groups_for(seed, count):
    ids = list(range(count))
    random.Random(seed).shuffle(ids)
    return [sorted(ids[start:start+32]) for start in range(0, count, 32)]


def selected(cache_item, record, name, kind, scale, image_token):
    features = record["features"][name]
    visual = len(record["image_positions"])
    ids = cache_item["input_ids"][0]
    valid = cache_item.get("attention_mask", torch.ones_like(cache_item["input_ids"]))[0].bool()
    mask = ((ids == image_token) if kind == "image" else (ids != image_token)) & valid
    raw = features[:visual] if kind == "image" else features[visual:]
    return raw / scale, float(mask.sum()) / len(raw)


def rows_for(zipped, wq, order, group, act):
    metrics = {w: {} for w in WIDTHS}
    for kind, values in zipped.items():
        z = torch.cat([x for x, _ in values])
        importances = torch.cat([torch.full((len(x),), p, dtype=torch.float64) for x, p in values])
        f = z.float()
        baseline = energy(F.linear(f, wq), importances)
        assert baseline > 0
        for width in WIDTHS:
            q = group(z, act, order, group=width, inverse=torch.argsort(order))
            delta = F.linear(q.float() - f, wq)
            metrics[width][kind] = (energy(delta, importances), baseline)
    return {str(width): {
        "image": values["image"][0] / values["image"][1],
        "text": values["text"][0] / values["text"][1],
        "pooled": sum(v[0] for v in values.values()) / sum(v[1] for v in values.values()),
    } for width, values in metrics.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--errors-output", type=Path,
                        help="Save fitted and held-out reconstruction matrices for follow-up comparisons")
    args = parser.parse_args()
    torch.set_num_threads(12)
    grouped, act, qweight = setup(args.root)
    manifest = json.loads((args.traces / "capture.json").read_text())
    assert manifest["samples"] == 128
    levels = groups_for(20261202, 128)
    traces = [torch.load(args.traces / f"sample-{i:03}.pt", mmap=True, map_location="cpu", weights_only=True)
              for i in range(128)]
    source = torch.load(manifest["cache"], map_location="cpu", weights_only=False)
    assert len(source) == len(traces) == 128
    model = Path(manifest["model"])
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    image_token = manifest["model_config"]["image_token_id"]
    _, checkpoint = checkpoint_scales(args.root, 8)
    fits = [{"train": [], "heldout": []} for _ in range(3)]
    for number, projection in enumerate(manifest["projections"], 1):
        w = load_weight(model, index, projection, "cpu")
        text, image = active_scales(checkpoint, projection, w)
        wq = qweight(w * text).float()
        bundles = [{kind: [selected(source[i], traces[i], projection, kind, scale, image_token)
                           for i in ids] for kind, scale in (("image", image), ("text", text))}
                   for ids in levels]
        for i, fit in enumerate(fits):
            scores = []
            for z, _ in bundles[i]["text"]:
                channel_energy = z.float().square()
                scores.append((channel_energy / channel_energy.mean(-1, keepdim=True).clamp_min(1e-20)).mean(0))
            order = torch.argsort(torch.stack(scores).mean(0), descending=True, stable=True)
            for label, split in (("train", bundles[i]), ("heldout", bundles[3])):
                errors = rows_for(split, wq, order, grouped, act)
                fit[label].append({"name": projection, "in_features": w.shape[1], "errors": errors})
        if number % 28 == 0:
            print(number, "of", len(manifest["projections"]), flush=True)
    if args.errors_output is not None:
        write_json(args.errors_output, {
            "holdout_indices": levels[3],
            "fits": [{"fit_indices": levels[i], **fit} for i, fit in enumerate(fits)],
        })
    result = []
    for fold, fit in enumerate(fits):
        budget = sum(row["in_features"] // 128 for row in fit["train"])
        assert budget == 6552
        supports = {criterion: allocate(fit["train"], budget, criterion, exact=True)["group_widths"]
                    for criterion in ("pooled", "modality_equal")}
        cores = {"uniform128": {r["name"]: 128 for r in fit["train"]}, **supports}
        performance = {method: {k: mean(r["errors"][str(code[r["name"]])][k] for r in fit["heldout"])
                                for k in ("text", "image", "pooled")} for method, code in cores.items()}
        result.append({"fit_sample_indices": levels[fold], "validation_scores": performance,
                       "different_projections": sum(a != b for a, b in zip(supports["pooled"].values(),
                                                                           supports["modality_equal"].values()))})
    write_json(args.output, {"scope": "Three disjoint 32-sample order/width fits with the same fourth set of "
                             "32 BF16 calibration prompts for scoring. Shared A8 checkpoint. Text order fits use BF16 traces.",
                             "holdout_indices": levels[3], "folds": result})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
