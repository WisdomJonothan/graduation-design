"""Capture calibrated BF16 prefill inputs for every Qwen2.5-VL-3B decoder projection."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch


from qwen_vl_layout import projection_shapes


def model_paths(root):
    model = root / "models/Qwen2.5-VL-3B-Instruct"
    cache = root / "author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
    return model, cache


def pick(mask, limit, generator):
    eligible = mask.nonzero(as_tuple=True)[0]
    order = torch.randperm(len(eligible), generator=generator)[:limit]
    return eligible[order].sort().values


def save_atomic(record, path):
    tmp = path.with_name(path.name + ".partial")
    torch.save(record, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Override the local Qwen2.5-VL checkpoint")
    parser.add_argument("--cache", type=Path, help="Override the frozen 128-sample input cache")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-cap-mib", type=int, default=12288)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--positions", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.samples <= 128 or args.positions < 1:
        parser.error("Expected 1-128 samples and at least one position per modality")
    torch.set_num_threads(4)
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_cap_mib * 2**20 / total))
    root = args.root.resolve()
    sys.path[:0] = [str(root), str(root / "author/masquant")]
    from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

    default_model, default_cache = model_paths(root)
    model_path = args.model.resolve() if args.model else default_model
    cache = args.cache.resolve() if args.cache else default_cache
    config = json.loads((model_path / "config.json").read_text())
    image_id = config["image_token_id"]
    names = tuple(projection_shapes(config))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "model": str(model_path),
        "model_config": config,
        "cache": str(cache),
        "cache_size": cache.stat().st_size,
        "device_type": args.device,
        "dtype": "bfloat16",
        "samples": args.samples,
        "positions_per_modality": args.positions,
        "seed": 2,
        "projections": names,
    }
    descriptor = json.dumps(fingerprint, indent=2)
    manifest = out / "capture.json"
    if manifest.exists() and manifest.read_text() != descriptor:
        raise RuntimeError(f"Existing trace parameters differ in {out}")
    if not manifest.exists():
        manifest.write_text(descriptor)
    pending = [i for i in range(args.samples) if not (out / f"sample-{i:03}.pt").exists()]
    if not pending:
        print("All captures already present", flush=True)
        return
    data = torch.load(cache, map_location="cpu", weights_only=False)
    if len(data) != 128:
        raise RuntimeError(f"Expected the original 128-sample MAS cache, got {len(data)}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": 0 if args.device == "cuda" else "cpu"},
        attn_implementation="flash_attention_2" if args.device == "cuda" else "sdpa",
    ).to(args.device).eval()
    modules = dict(model.named_modules())
    selected = torch.empty(0, dtype=torch.int64)
    features = {}

    def hook(name):
        def observe(module, inputs):
            x = inputs[0]
            if name in features or x.ndim != 3 or x.shape[0] != 1:
                raise RuntimeError(f"Unexpected projection input: {name} {tuple(x.shape)}")
            features[name] = x[0].index_select(0, selected).detach().cpu()
        return observe

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    with torch.inference_mode():
        for i in pending:
            batch = {k: v for k, v in data[i].items() if isinstance(v, torch.Tensor)}
            ids = batch["input_ids"][0]
            image = ids == image_id
            valid = batch.get("attention_mask", torch.ones_like(batch["input_ids"]))[0].bool()
            gen = torch.Generator().manual_seed(2 + i)
            visual = pick(image & valid, args.positions, gen)
            text = pick(~image & valid, args.positions, gen)
            if not len(visual) or not len(text):
                raise RuntimeError(f"Sample {i} missing image or text")
            selected = torch.cat((visual, text)).to(args.device)
            features.clear()
            model.model(**{k: v.to(args.device) for k, v in batch.items()}, use_cache=False)
            if len(features) != len(names):
                raise RuntimeError(f"Sample {i} captured {len(features)} projections")
            save_atomic({"index": i, "tokens": ids.numel(), "image_positions": visual,
                         "text_positions": text, "features": features}, out / f"sample-{i:03}.pt")
            reserved = torch.cuda.max_memory_reserved() // 2**20 if args.device == "cuda" else 0
            print(f"trace {i+1}/{args.samples} tokens={ids.numel()} peak_reserved_MiB={reserved}", flush=True)
    for handle in handles:
        handle.remove()
    print("Capture complete", flush=True)


if __name__ == "__main__":
    main()



