"""Attribute paired A4/A8 checkpoint projection errors on the same saved BF16 inputs."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch
import torch.nn.functional as F

from fit_widths import active_scales, checkpoint_scales, energy, load_weight, setup, sha256, write_json


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    grouped, act, weight_quant = setup(args.root)
    model = args.root / "models/Qwen2.5-VL-3B-Instruct"
    weights = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    image_id = json.loads((model / "config.json").read_text())["image_token_id"]
    references, masks = [], []
    if args.traces:
        capture = json.loads((args.traces / "capture.json").read_text())
        for i in range(0, capture["samples"], args.stride):
            entry = torch.load(args.traces / f"sample-{i:03}.pt", weights_only=True, map_location="cpu", mmap=True)
            assert entry["index"] == i
            visual, text = len(entry["image_positions"]), len(entry["text_positions"])
            references.append(entry["features"])
            masks.append(torch.arange(visual + text) < visual)
        expected = 252
    else:
        source = args.root / "results/w4a4-diagnosis16"
        for i in range(16):
            trace = torch.load(source / f"reference-{i}.pt", weights_only=True, map_location="cpu")
            meta = json.loads((source / f"bf16-sample-{i}.json").read_text())
            assert meta["calibration_index"] == i
            pos = meta["selected_positions"]
            masks.append(trace["input_ids"][0, pos] == image_id)
            references.append({k.removeprefix("input:"): v for k, v in trace.items() if k.startswith("input:")})
        expected = 28
    names = sorted(references[0], key=lambda name: (int(name.split(".layers.")[1].split(".")[0]), name))
    assert len(names) == expected and all(set(r) == set(names) for r in references)
    configs = {}
    for bits in (4, 8):
        scale_path, scales = checkpoint_scales(args.root, bits)
        cmc_path = args.root / f"results/w4a{bits}-work/cmc-rank02.pt"
        cmc = torch.load(cmc_path, map_location="cpu", mmap=True, weights_only=True)["vision"]
        configs[f"calA{bits}"] = (scale_path, scales, cmc_path, cmc)
    modes = ("w4_only", "w4_with_cmc", "w4a4_per_token_with_cmc", "w4a4_g64_with_cmc")
    rows = []
    for name in names:
        weight = load_weight(model, weights, name, "cpu")
        ref_weight = weight.float()
        for kind in ("image", "text"):
            chunks = [trace[name][m if kind == "image" else ~m] for trace, m in zip(references, masks)]
            x = torch.cat(chunks)
            ref = F.linear(x.float(), ref_weight)
            norm = energy(ref)
            metrics = {}
            for label, (_, scales, _, factors) in configs.items():
                t, v = active_scales(scales, name, weight)
                w4 = weight_quant(weight * t).float()
                z = x / (v if kind == "image" else t)
                cmc = 0
                if kind == "image" and name in factors:
                    factor = factors[name]
                    cmc = ((z @ factor["L"].bfloat16()) @ factor["R"].bfloat16()).float()
                unquant_act = F.linear(z.float(), w4)
                per_token = F.linear(act(z).float(), w4)
                group64 = F.linear(grouped(z, act, group=64).float(), w4)
                outputs = (unquant_act, unquant_act + cmc, per_token + cmc, group64 + cmc)
                metrics[label] = {mode: energy(y - ref) / norm for mode, y in zip(modes, outputs)}
                metrics[label]["group64_activation_only"] = energy(group64 - unquant_act) / norm
                if kind == "image":
                    modality_weight = weight_quant(weight * v).float()
                    q_group = grouped(z, act, group=64).float()
                    metrics[label]["separate_weight_clean_act"] = energy(F.linear(z.float(), modality_weight) - ref) / norm
                    metrics[label]["separate_weight_group64"] = energy(F.linear(q_group, modality_weight) - ref) / norm
            rows.append({"projection": name, "modality": kind, "tokens": x.shape[0], **metrics})
        print(name, flush=True)
    medians = {}
    for kind in ("image", "text"):
        subset = [r for r in rows if r["modality"] == kind]
        medians[kind] = {label: {key: median(r[label][key] for r in subset) for key in subset[0][label]}
                         for label in configs}
    local_stats = []
    layers = sorted({int(r["projection"].split(".layers.")[1].split(".")[0]) for r in rows})
    for layer in layers:
        subset = [r for r in rows if f".layers.{layer}." in r["projection"]]
        metric = "w4a4_g64_with_cmc"
        local_stats.append({"layer_zero_based": layer,
                            **{k: mean(r[k][metric] for r in subset) for k in configs}})
    summary = {"scope": f"{len(references)} BF16 prefill samples, {len(names)} projections. "
                        "Errors use the same local teacher targets. " 
                        "FP32 scoring and BF16 factor application. No activation propagation or generation.",
               "sources": {label: {"scales": str(p), "scale_sha256": sha256(p), "cmc": str(c)}
                           for label, (p, _, c, _) in configs.items()},
               "medians": medians, "layers": local_stats, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, summary)
    print(json.dumps(medians, indent=2), flush=True)


if __name__ == "__main__":
    main()


