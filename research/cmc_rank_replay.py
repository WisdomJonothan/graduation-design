"""Measure the cost and local error of truncating rank-0.2 MASQuant adapters."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from fit_widths import active_scales, checkpoint_scales, energy, load_weight, setup, sha256, write_json
from qwen_vl_layout import projection_shapes


def rank_for(in_size, out_size, ratio):
    return max(32, int(min(in_size, out_size) * ratio)) if ratio else 0


def truncate(bank, ratio):
    ranks = {name: rank_for(factor["L"].shape[0], factor["R"].shape[1], ratio) for name, factor in bank.items()}
    return truncate_by_rank(bank, ranks)


def truncate_by_rank(bank, ranks):
    if set(bank) != set(ranks):
        raise ValueError("Rank map and CMC projections differ")
    output = {}
    for name, factor in bank.items():
        rank = ranks[name]
        if type(rank) is not int or not 0 < rank <= factor["rank"]:
            raise ValueError(f"Unsupported CMC rank at {name}: {rank}")
        output[name] = {**factor, "rank": rank, "L": factor["L"][:, :rank], "R": factor["R"][:rank]}
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--scales", type=Path)
    parser.add_argument("--cmc", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(12)
    grouped, act, quant_weight = setup(args.root)
    trace_config = json.loads((args.traces / "capture.json").read_text())
    model = Path(trace_config["model"])
    weights = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    records = [torch.load(args.traces / f"sample-{i:03}.pt", map_location="cpu", weights_only=True, mmap=True)
               for i in range(trace_config["samples"])]
    if args.scales is None:
        scales_path, scales = checkpoint_scales(args.root, 8)
    else:
        scales_path = args.scales.resolve()
        scales = torch.load(scales_path, map_location="cpu", weights_only=True)
    saved = torch.load(args.mapping, map_location="cpu", weights_only=True)
    assert saved["metadata"]["scale_sha256"] == sha256(scales_path)
    mappings = saved["mappings"]
    cmc_path = args.cmc.resolve() if args.cmc else args.root / "results/w4a8-work/cmc-rank02.pt"
    bank = torch.load(cmc_path, map_location="cpu", weights_only=True, mmap=True)["vision"]
    names = [name for name in trace_config["projections"] if name in bank]
    shapes = projection_shapes(trace_config["model_config"])
    expected = {name for name in shapes if not name.endswith(".down_proj")}
    if set(trace_config["projections"]) != set(shapes) or set(bank) != expected or set(mappings) != set(shapes):
        raise ValueError("Model, traces, permutations and compensated projections differ")

    ratios = (0., .05, .1, .2)
    total_entries = {str(k): 0 for k in ratios}
    data = []
    for i, name in enumerate(names, 1):
        weight = load_weight(model, weights, name, "cpu")
        t, v = active_scales(scales, name, weight)
        w4 = quant_weight(weight * t).float()
        order = mappings[name]["image"]
        x = torch.cat([r["features"][name][:len(r["image_positions"])] for r in records])
        z = x / v
        ref = F.linear(x.float(), weight.float())
        ref_energy = energy(ref)
        pred = F.linear(grouped(z, act, order).float(), w4)
        left, right = bank[name]["L"].bfloat16(), bank[name]["R"].bfloat16()
        assert rank_for(weight.shape[1], weight.shape[0], .2) == left.shape[1] == right.shape[0]
        error = {}
        for ratio in ratios:
            rank = rank_for(weight.shape[1], weight.shape[0], ratio)
            total_entries[str(ratio)] += rank * sum(weight.shape)
            correction = ((z @ left[:, :rank]) @ right[:rank]).float() if rank else 0
            error[str(ratio)] = energy(pred + correction - ref) / ref_energy
        data.append({"name": name, "n_tokens": x.shape[0], "in": weight.shape[1],
                     "out": weight.shape[0], "relative_mse": error})
        if i % 36 == 0:
            print("CMC replay", i, len(names), flush=True)
    report = {str(r): {"bf16_runtime_bytes": 2 * total_entries[str(r)],
                       "mean_relative_mse": sum(x["relative_mse"][str(r)] for x in data) / len(data),
                       "median_relative_mse": median(x["relative_mse"][str(r)] for x in data)}
              for r in ratios}
    write_json(args.output, {"scope": f"Image rows of {len(records)} BF16 calibration prefill samples; {len(bank)} CMC projections. "
                             "Reference is the original BF16 weight projection; group64 and image permutation frozen.",
                             "stats": report, "scales_sha256": sha256(scales_path), "cmc": str(cmc_path),
                             "projection_rows": data})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
