"""Measure isolated activation quantization error on frozen BF16 projection inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
from safetensors import safe_open


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def energy(x):
    return x.double().square().sum().item()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--text-order-control", action="store_true",
                   help="Measure the frozen text ordering on both input modalities.")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    sys.path[:0] = [str(args.root), str(args.root / "author/masquant")]
    from group_a4 import grouped
    from quantize.quantizer import UniformAffineQuantizer

    torch.set_num_threads(6)
    qact = UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_token")
    qw = UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_channel")
    state = torch.load(args.mapping, weights_only=True, map_location="cpu")
    scales_file, = (args.root / "results/w4a8-work/training").rglob("mas_parameters.pth")
    assert digest(scales_file) == state["metadata"]["scale_sha256"]
    scales = torch.load(scales_file, weights_only=True, map_location="cpu")
    model = args.root / "models/Qwen2.5-VL-3B-Instruct"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    image_id = json.loads((model / "config.json").read_text())["image_token_id"]
    source = args.root / "results/w4a4-diagnosis16"
    references = []
    masks = []
    for i in range(16):
        path = source / f"reference-{i}.pt"
        trace = torch.load(path, weights_only=True, map_location="cpu")
        info = json.loads((source / f"bf16-sample-{i}.json").read_text())
        assert info["calibration_index"] == i
        positions = info["selected_positions"]
        assert len(set(positions)) == len(positions)
        mask = trace["input_ids"][0, positions] == image_id
        assert 0 < mask.sum() <= 32 and 0 < (~mask).sum() <= 32
        references.append({k.removeprefix("input:"): v for k, v in trace.items() if k.startswith("input:")})
        masks.append(mask)
    names = sorted(references[0])
    assert len(names) == 28 and all(set(r) == set(names) for r in references)
    rows = []
    variants = ["per_token", "contiguous64", "shared64", "modal64"]
    if args.text_order_control:
        variants.append("text_order64")
    for name in names:
        layer, suffix = name.split(".layers.")[1].split(".", 1)
        assert 0 <= int(layer) < 4
        mapping = state["mappings"][name]
        key = f"model.layers.{layer}.{suffix}.weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as shard:
            weight = shard.get_tensor(key).to(torch.bfloat16)
        params = scales[int(layer)]
        down = suffix == "mlp.down_proj"
        text_key = suffix + ".text_smooth_scale"
        assert (text_key not in params) == down
        text_scale = torch.ones(weight.shape[1], dtype=torch.bfloat16) if down else params[text_key]
        wq = qw(weight * text_scale).float()
        if down:
            assert mapping["image_samples"] == 0 and torch.equal(mapping["image"], mapping["text"])
        for modality in ["image", "text"]:
            actual = "text" if down else modality
            scale = params[suffix + ".vision_smooth_scale"] if actual == "image" else text_scale
            samples = [r[name][mask if modality == "image" else ~mask] for r, mask in zip(references, masks)]
            assert all(x.dtype == torch.bfloat16 and x.shape[1] == weight.shape[1] for x in samples)
            z = torch.cat(samples) / scale
            assert torch.isfinite(z).all()
            # FP32 projections isolate the effect of changing the activation. Weight,
            # bias and the additive CMC branch are fixed for both sides of the difference.
            signal_z = energy(z)
            signal_y = energy(torch.nn.functional.linear(z.float(), wq))
            for variant in variants:
                if variant == "per_token":
                    z_quant = qact(z)
                else:
                    order = {"contiguous64": None, "shared64": mapping["shared"],
                             "modal64": mapping[actual], "text_order64": mapping["text"]}[variant]
                    z_quant = grouped(z, qact, order)
                residual = z_quant.float() - z.float()
                projected = torch.nn.functional.linear(residual, wq)
                rows.append({"layer": int(layer), "projection": suffix, "input_modality": modality,
                             "scale_branch": actual, "variant": variant, "tokens": z.shape[0],
                             "activation_relative_mse": energy(residual) / signal_z,
                             "projected_relative_mse": energy(projected) / signal_y})
    summary = {}
    for modality in ["image", "text"]:
        subset = [r for r in rows if r["input_modality"] == modality]
        summary[modality] = {}
        for metric in ["activation_relative_mse", "projected_relative_mse"]:
            summary[modality][metric] = {
                v: statistics.median(r[metric] for r in subset if r["variant"] == v) for v in variants}
        by_variant = {v: [r["projected_relative_mse"] for r in subset if r["variant"] == v]
                      for v in variants}
        summary[modality]["modal_better_than_shared_projected"] = sum(
            x < y for x, y in zip(by_variant["modal64"], by_variant["shared64"]))
    report = dict(model=model.name, scale_sha256=digest(scales_file), mapping_sha256=digest(args.mapping),
                  group_code_sha256=digest(args.root / "group_a4.py"),
                  projection_count=len(names), recorded_layers=[0, 1, 2, 3], calibration_examples=16,
                  tokens={"image": sum(int(m.sum()) for m in masks), "text": sum(int((~m).sum()) for m in masks)},
                  aggregation="Squared residual energy / reference energy over selected positions pooled from 16 calibration examples, then median over 28 projections for each modality. All output channels.",
                  scope="BF16 teacher projection inputs, frozen A8 MAS scales, inference W4A4. FP32 projected activation-only residual against W4 weight-only reference. Down projections route all tokens through the text branch.",
                  summary=summary, rows=rows)
    dest = args.output / "projection-replay.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(dest)
    print(json.dumps({k: report[k] for k in ["tokens", "projection_count", "summary"]}, indent=2))


if __name__ == "__main__":
    main()
