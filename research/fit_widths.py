"""Measure projected activation error and freeze equal-budget W4A4 width maps."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

from allocate_group_widths import WIDTHS, allocate
from qwen_vl_layout import projection_shapes, scale_counts


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def setup(root):
    sys.path[:0] = [str(root), str(root / "author/masquant")]
    from group_a4 import grouped
    from quantize.quantizer import UniformAffineQuantizer

    return (grouped,
            UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_token"),
            UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_channel"))


def load_weight(model, index, name, device):
    key = name.replace("model.language_model.", "model.") + ".weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as shard:
        return shard.get_tensor(key).to(device, torch.bfloat16)


def checkpoint_scales(root, bits):
    checkpoint = root / f"results/w4a{bits}-work"
    path, = (checkpoint / "training").rglob("mas_parameters.pth")
    return path, torch.load(path, map_location="cpu", weights_only=True)


def active_scales(scales, name, weight):
    layer, suffix = name.split(".layers.")[1].split(".", 1)
    down = suffix == "mlp.down_proj"
    if down:
        ones = weight.new_ones(weight.shape[1])
        return ones, ones
    bundle = scales[int(layer)]
    return tuple(bundle[f"{suffix}.{kind}_smooth_scale"].to(weight.device, weight.dtype)
                 for kind in ("text", "vision"))


def energy(value, row_weights=None):
    if row_weights is None:
        return float(value.square().sum(dtype=torch.float64))
    return float(value.square().sum(dim=1, dtype=torch.float64) @ row_weights)


def ratio_row(name, width_stats, dimension, folds):
    values = {}
    for width in WIDTHS:
        stats = width_stats[width]
        image_err, image_ref = (sum(stats[i]["image"][j] for i in folds) for j in (0, 1))
        text_err, text_ref = (sum(stats[i]["text"][j] for i in folds) for j in (0, 1))
        values[str(width)] = {"image": image_err / image_ref,
                              "text": text_err / text_ref,
                              "pooled": (image_err + text_err) / (image_ref + text_ref)}
    return {"name": name, "in_features": dimension, "errors": values}


def match_shuffle(mapping, rows, seed):
    rng = random.Random(seed)
    buckets = {}
    for row in rows:
        buckets.setdefault(row["in_features"], []).append(row["name"])
    alternative = {}
    for names in buckets.values():
        choices = [mapping[name] for name in names]
        rng.shuffle(choices)
        alternative.update(zip(names, choices))
    return alternative


def objective(errors, assignment, criterion):
    mapped = [row["errors"][str(assignment[row["name"]])] for row in errors]
    if criterion == "pooled":
        return sum(e["pooled"] for e in mapped)
    return sum((e["image"] + e["text"]) / 2 for e in mapped)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--scales", type=Path, help="Matching A8 calibration parameter file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--population-weighted", action="store_true",
                        help="Account for token sampling frequency within each prompt")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 3072 * 2**20 / total))
    grouped, act, quant_weight = setup(args.root)
    capture = json.loads((args.traces / "capture.json").read_text())
    names = capture["projections"]
    shapes = projection_shapes(capture["model_config"])
    if tuple(shapes) != tuple(names) or capture["samples"] != 128:
        raise RuntimeError("Expected every decoder projection for the 128 calibration samples")
    model = Path(capture["model"])
    weights = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    if args.scales is None:
        scale_path, scales = checkpoint_scales(args.root, 8)
    else:
        scale_path = args.scales
        scales = torch.load(scale_path, map_location="cpu", weights_only=True)
    mapping = torch.load(args.mapping, map_location="cpu", weights_only=True)
    if mapping["metadata"]["scale_sha256"] != sha256(scale_path) or set(mapping["mappings"]) != set(names):
        raise RuntimeError("Trace, calibration and permutation do not match")
    records = [torch.load(args.traces / f"sample-{i:03}.pt", mmap=True, map_location="cpu", weights_only=True)
               for i in range(capture["samples"])]
    for i, trace in enumerate(records):
        if trace["index"] != i or set(trace["features"]) != set(names):
            raise RuntimeError(f"Incomplete sample trace {i}")
    importance = None
    token_counts = None
    if args.population_weighted:
        raw = torch.load(Path(capture["cache"]), map_location="cpu", weights_only=False)
        image_id = capture["model_config"]["image_token_id"]
        token_counts = {modality: [] for modality in ("image", "text")}
        ratios = {modality: [] for modality in token_counts}
        for trace, entry in zip(records, raw):
            ids = entry["input_ids"][0]
            valid = entry.get("attention_mask", torch.ones_like(entry["input_ids"]))[0].bool()
            assert ids.numel() == trace["tokens"]
            for kind, mask in (("image", ids == image_id), ("text", ids != image_id)):
                selected = trace[f"{kind}_positions"]
                pool = mask & valid
                assert pool[selected].all()
                count = int(pool.sum())
                token_counts[kind].append(count)
                ratios[kind].append(torch.full((len(selected),), count / len(selected), dtype=torch.float64))
        importance = {(fold, modality): torch.cat(values[fold::2]).to(args.device)
                      for modality, values in ratios.items() for fold in (0, 1)}
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    scores = {"all": [], "even": [], "odd": []}
    for number, name in enumerate(names, 1):
        weight = load_weight(model, weights, name, args.device)
        assert tuple(weight.shape) == shapes[name]
        text_scale, image_scale = active_scales(scales, name, weight)
        wq = quant_weight(weight * text_scale).float()
        order = mapping["mappings"][name]["text"].to(args.device)
        inverse = torch.argsort(order)
        stats = {width: [{}, {}] for width in WIDTHS}
        for fold in (0, 1):
            for modality, scale in (("image", image_scale), ("text", text_scale)):
                chunks = []
                for trace in records[fold::2]:
                    count = len(trace["image_positions"])
                    x = trace["features"][name]
                    chunks.append(x[:count] if modality == "image" else x[count:])
                z = torch.cat(chunks).to(args.device) / scale
                # The projection is accumulated in FP32 to measure an activation-only residual.
                # The frozen CMC bypass uses unquantized activations and cancels.
                zf = z.float()
                row_weights = importance[fold, modality] if importance is not None else None
                ref = energy(F.linear(zf, wq), row_weights)
                if ref <= 0:
                    raise RuntimeError(f"Zero reference projection energy: {name} {modality}")
                for width in WIDTHS:
                    zq = grouped(z, act, order, group=width, inverse=inverse)
                    residual = F.linear(zq.float() - zf, wq)
                    stats[width][fold][modality] = (energy(residual, row_weights), ref)
        for label, folds in (("all", (0, 1)), ("even", (0,)), ("odd", (1,))):
            scores[label].append(ratio_row(name, stats, weight.shape[1], folds))
        if number % 7 == 0:
            print(f"replayed {number}/{len(names)} projections", flush=True)

    rows = scores["all"]
    budget = sum(row["in_features"] // 128 for row in rows)
    assert budget == scale_counts(shapes)[128]
    uniform = {row["name"]: 128 for row in rows}
    techniques = ("pooled", "modality_equal")
    fit = {key: allocate(rows, budget, key, exact=True) for key in techniques}
    methods = {"uniform128": uniform, **{k: fit[k]["group_widths"] for k in techniques},
               "shuffle": match_shuffle(fit["modality_equal"]["group_widths"], rows, seed=2)}
    cross_fold = {}
    for fit_on, test_on in (("even", "odd"), ("odd", "even")):
        cross_fold[test_on] = {}
        for key in techniques:
            candidate = allocate(scores[fit_on], budget, key, exact=True)["group_widths"]
            cross_fold[test_on][key] = {
                "uniform_error": objective(scores[test_on], uniform, key),
                "fitted_error": objective(scores[test_on], candidate, key),
            }
    metadata = {"scale_sha256": sha256(scale_path), "mapping_sha256": sha256(args.mapping),
                "trace_config": capture, "projection_count": len(names),
                "scale_budget": budget, "permutation": "text order for both modalities",
                "population_weighted": args.population_weighted,
                "source_token_counts": {k: sum(v) for k, v in token_counts.items()} if token_counts else None,
                "random_width_seed": 2, "methods": methods, "cross_fold": cross_fold,
                "trace_scope": "BF16 prefill; held-out folds use a previously fitted common permutation",
                "width_counts": {label: Counter(assignment.values()) for label, assignment in methods.items()},
                "errors": {label: {key: objective(rows, assignment, key) for key in techniques}
                           for label, assignment in methods.items()}}
    for label, assignment in methods.items():
        cost = sum(row["in_features"] // assignment[row["name"]] for row in rows)
        if cost != budget:
            raise RuntimeError(f"Unexpected budget for {label}: {cost}")
    write_json(output / "errors.json", scores)
    write_json(output / "widths.json", metadata)
    print(json.dumps({k: metadata[k] for k in ("width_counts", "errors", "cross_fold")}), flush=True)


if __name__ == "__main__":
    main()


