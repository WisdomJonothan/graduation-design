"""Two-fold CPU replay of W4A4 group widths under the uniform-128 scale budget."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from projection_replay import digest, energy


def best_assignment(costs, losses, budget):
    """Exact multiple-choice knapsack: after each layer keep the best objective for each cost."""
    states = {0: (0., ())}
    for choices, errors in zip(costs, losses):
        expanded = {}
        for spent, (obj, widths) in states.items():
            for w in (64, 128, 256):
                total = spent + choices[w]
                if total <= budget:
                    candidate = (obj + errors[w], widths + (w,))
                    if total not in expanded or candidate < expanded[total]:
                        expanded[total] = candidate
        states = expanded
    total, (optimum, widths) = min(states.items(), key=lambda item: (item[1][0], item[0]))
    return list(widths), total, optimum


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sys.path[:0] = [str(a.root), str(a.root / "author/masquant")]
    from group_a4 import grouped
    from quantize.quantizer import UniformAffineQuantizer
    torch.set_num_threads(6)
    qm = UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_token")
    qw = UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_channel")
    state = torch.load(a.mapping, map_location="cpu", weights_only=True)
    scales_file, = (a.root / "results/w4a8-work/training").rglob("mas_parameters.pth")
    assert digest(scales_file) == state["metadata"]["scale_sha256"]
    scales = torch.load(scales_file, map_location="cpu", weights_only=True)
    model = a.root / "models/Qwen2.5-VL-3B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    image_id = json.loads((model / "config.json").read_text())["image_token_id"]
    source = a.root / "results/w4a4-diagnosis16"
    refs = []
    masks = []
    for i in range(16):
        r = torch.load(source / f"reference-{i}.pt", map_location="cpu", weights_only=True)
        info = json.loads((source / f"bf16-sample-{i}.json").read_text())
        assert info["calibration_index"] == i
        positions = info["selected_positions"]
        mask = r["input_ids"][0, positions] == image_id
        assert len(set(positions)) == len(positions) and mask.any() and (~mask).any()
        refs.append({k.removeprefix("input:"): v for k, v in r.items() if k.startswith("input:")})
        masks.append(mask)
    names = sorted(refs[0])
    assert len(names) == 28 and all(set(r) == set(names) for r in refs)
    widths = (64, 128, 256)
    halves = ("first8", "last8")
    observed = {}
    costs = []
    for name in names:
        layer, suffix = name.split(".layers.")[1].split(".", 1)
        assert int(layer) in range(4)
        key = f"model.layers.{layer}.{suffix}.weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as shard:
            w = shard.get_tensor(key).to(torch.bfloat16)
        down = suffix == "mlp.down_proj"
        params = scales[int(layer)]
        st = torch.ones(w.shape[1], dtype=torch.bfloat16) if down else params[suffix + ".text_smooth_scale"]
        quant_weight = qw(w * st).float()
        assert w.shape[1] % 256 == 0
        costs.append({size: w.shape[1] // size for size in widths})
        projection = observed[name] = {}
        for modality in ["image", "text"]:
            actual = "text" if down else modality
            order = state["mappings"][name][actual]
            scale = st if actual == "text" else params[suffix + ".vision_smooth_scale"]
            samples = [r[name][m if modality == "image" else ~m] for r, m in zip(refs, masks)]
            for half, subset in zip(halves, (samples[:8], samples[8:])):
                z = torch.cat(subset) / scale
                denom = energy(torch.nn.functional.linear(z.float(), quant_weight))
                assert denom > 0 and torch.isfinite(z).all()
                record = projection.setdefault(half, {}).setdefault(modality, {})
                for size in widths:
                    quant = grouped(z, qm, order, size)
                    diff = torch.nn.functional.linear(quant.float() - z.float(), quant_weight)
                    record[size] = energy(diff) / denom

    def measure(assign, half):
        means = {modality: sum(observed[n][half][modality][size] for n, size in zip(names, assign)) / len(names)
                 for modality in ["image", "text"]}
        return {**means, "equal_weight_mean": sum(means.values()) / 2}

    budget = sum(c[128] for c in costs)
    fixed = {size: {"scales_per_token": sum(c[size] for c in costs),
                    **{half: measure([size] * len(names), half) for half in halves}} for size in widths}
    folds = {}
    for training, test in [halves, halves[::-1]]:
        loss = [{size: sum(observed[n][training][m][size] for m in ("text", "image")) / 2
                 for size in widths} for n in names]
        chosen, spent, opt = best_assignment(costs, loss, budget)
        assert sum(c[s] for c, s in zip(costs, chosen)) == spent <= budget
        train_score = measure(chosen, training)
        assert abs(train_score["equal_weight_mean"] - opt / len(names)) < 1e-12
        assert train_score["equal_weight_mean"] <= fixed[128][training]["equal_weight_mean"] + 1e-12
        holdout = measure(chosen, test)
        folds[training] = {"test_half": test, "scales_per_token": spent, "widths": dict(zip(names, chosen)),
                           "counts": dict(Counter(chosen)), "train": train_score, "test": holdout,
                           "test_improvement_relative_to_uniform128":
                               1 - holdout["equal_weight_mean"] / fixed[128][test]["equal_weight_mean"]}
    # Independent brute-force check on the first four projections under their local uniform-128 budget.
    from itertools import product
    n = 4
    sub_budget = sum(c[128] for c in costs[:n])
    _, _, sub_opt = best_assignment(costs[:n], loss[:n], sub_budget)
    enumerated = min(sum(errors[s] for s, errors in zip(seq, loss[:n])) for seq in product(widths, repeat=n)
                     if sum(c[s] for s, c in zip(seq, costs[:n])) <= sub_budget)
    assert abs(enumerated - sub_opt) < 1e-12
    report = {"budget": budget, "scope": "First four blocks, 28 projections, 16 calibration traces. Frozen group rankings used the 128-sample calibration set which includes both halves.",
              "objective": "Per projection and modality pooled projected relative squared error, averaged equally over projections and modalities. Each projection uses one width for both modalities.",
              "half_indices": {"first8": list(range(8)), "last8": list(range(8, 16))},
              "projection_names": names, "costs_in_order": costs, "uniform": fixed,
              "assignment_agreement": sum(folds["first8"]["widths"][name] == folds["last8"]["widths"][name] for name in names),
              "calA8_scale_sha256": digest(scales_file), "mapping_sha256": digest(a.mapping),
              "enumeration_check_n": n, "folds": folds, "measurements": observed}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(a.output)
    print("complete", budget, report["assignment_agreement"], flush=True)


if __name__ == "__main__":
    main()
