"""Freeze, capture and solve the budgeted W4A4 group-width study on all decoder projections."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

root = Path.home() / "masquant-repro"
base = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root / "author/masquant")]
mapping_path = Path("/homeB/wujiaheng/masquant-group64-20261201/mapping.pt")
model_path = root / "models/Qwen2.5-VL-3B-Instruct"
cache = root / "author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
widths = (64, 128, 256)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def register():
    sm, = (root / "results/w4a8-work/training").rglob("mas_parameters.pth")
    manifest = {"selection": "All 128 fixed calibration examples. Four evenly spaced non-overlapping positions in each present modality per example (all if fewer). Fixed across widths and layers.",
                "objective": "Projection- and modality-balanced normalized W4-projected activation-error energy on BF16 teacher inputs. Both modalities in a projection share one width.",
                "widths": widths, "uniform128_budget": 6552, "source_sha256": sha(Path(__file__)),
                "eval_sha256": sha(base / "eval_full_widths.py"), "group_sha256": sha(root / "group_a4.py"),
                "model_index_sha256": sha(model_path / "model.safetensors.index.json"), "model_path": str(model_path),
                "scales": str(sm), "scales_sha256": sha(sm), "cmc": str(root / "results/w4a8-work/cmc-rank02.pt"),
                "cmc_sha256": sha(root / "results/w4a8-work/cmc-rank02.pt"), "mapping_sha256": sha(mapping_path),
                "cache_sha256": sha(cache),
                "plans": {str(size): {"path": str(p), "sha256": sha(p)} for size, p in
                          [(32, root / "results/w4a4-clip-20261201/plan.json"),
                           (128, Path("/homeB/wujiaheng/masquant-replication128-20261201/plan.json"))]} }
    path = base / "registered.json"
    if path.exists():
        assert read(path) == json.loads(json.dumps(manifest))
    else:
        save(path, manifest)


@torch.inference_mode()
def capture():
    from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
    manifest = read(base / "registered.json")
    assert sha(cache) == manifest["cache_sha256"]
    tag = sha(base / "registered.json")
    tensors = torch.load(cache, map_location="cpu", weights_only=False)
    assert len(tensors) == 128
    idspec = json.loads((model_path / "config.json").read_text())["image_token_id"]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                    device_map={"": 0}, attn_implementation="flash_attention_2").eval()
    mapping = torch.load(mapping_path, map_location="cpu", weights_only=True)["mappings"]
    modules = dict(model.named_modules())
    assert len(mapping) == 252 and all(isinstance(modules[k], torch.nn.Linear) for k in mapping)
    folder = base / "capture"
    folder.mkdir(exist_ok=True)
    selected = {}
    pos = None
    def hook(name):
        def capture_tensor(module, args):
            selected[name] = args[0][0].index_select(0, pos).detach()
        return capture_tensor
    handles = [modules[k].register_forward_pre_hook(hook(k)) for k in mapping]
    for i, sample in enumerate(tensors):
        ids = sample["input_ids"][0]
        mask = ids == idspec
        positions = []
        for m in (mask, ~mask):
            pool = torch.where(m)[0]
            size = min(4, len(pool))
            if size:
                positions.extend(pool[torch.linspace(0, len(pool)-1, size).long()].tolist())
        assert positions and len(set(positions)) == len(positions)
        image = mask[positions]
        dst = folder / f"{i:03d}.pt"
        if dst.exists():
            stored = torch.load(dst, map_location="cpu", weights_only=True, mmap=True)
            assert stored["tag"] == tag and len(stored["activations"]) == 252 and stored["positions"] == positions
            continue
        selected.clear()
        pos = torch.tensor(positions, device="cuda")
        inputs = {k: v.cuda() for k, v in sample.items() if torch.is_tensor(v)}
        model(**inputs, use_cache=False)
        assert set(selected) == set(mapping)
        cpu = {k: v.cpu() for k, v in selected.items()}
        assert all(v.dtype == torch.bfloat16 and torch.isfinite(v).all() for v in cpu.values())
        tmp = dst.with_suffix(".tmp")
        torch.save({"tag": tag, "sample": i, "positions": positions, "image_mask": image,
                    "activations": cpu}, tmp)
        tmp.replace(dst)
        print("captured", i + 1, flush=True)
    for h in handles:
        h.remove()
    save(base / "captured.json", {"examples": 128, "projections": 252, "tag": tag})


def solve_dp(dimensions, losses, budget):
    old = np.full(budget + 1, np.inf)
    old[0] = 0
    choices = np.full((len(dimensions), budget + 1), -1, dtype=np.int8)
    for i, d in enumerate(dimensions):
        new = np.full_like(old, np.inf)
        for j, width in enumerate(widths):
            cost = d // width
            candidate = old[:-cost] + losses[i, j]
            lower = candidate < new[cost:]
            new[cost:][lower] = candidate[lower]
            choices[i, cost:][lower] = j
        old = new
    spent = int(np.argmin(old))
    best = float(np.min(old))
    assigned = []
    k = spent
    for i in range(len(dimensions)-1, -1, -1):
        j = choices[i, k]
        assert j >= 0
        assigned.append(widths[j])
        k -= dimensions[i] // widths[j]
    assert k == 0
    result = assigned[::-1]
    assert abs(best - sum(losses[i, widths.index(v)] for i, v in enumerate(result))) < 1e-9
    return result, spent


@torch.inference_mode()
def solve():
    from group_a4 import grouped
    from quantize.quantizer import UniformAffineQuantizer
    torch.set_num_threads(6)
    reg = read(base / "registered.json")
    tag = sha(base / "registered.json")
    assert read(base / "captured.json")["tag"] == tag and sha(mapping_path) == reg["mapping_sha256"]
    sd = torch.load(mapping_path, weights_only=True, map_location="cpu")
    assert sd["metadata"]["scale_sha256"] == reg["scales_sha256"]
    scales = torch.load(reg["scales"], weights_only=True, map_location="cpu")
    names = sorted(sd["mappings"])
    records = [torch.load(base / "capture" / f"{i:03d}.pt", weights_only=True, map_location="cpu", mmap=True)
               for i in range(128)]
    assert all(r["tag"] == tag and r["sample"] == i for i, r in enumerate(records))
    qm = UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_token")
    qw = UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_channel")
    index = read(model_path / "model.safetensors.index.json")["weight_map"]
    modules = base / "measurements"
    modules.mkdir(exist_ok=True)
    pieces = []
    for name in names:
        dst = modules / f"{name}.json"
        if dst.is_file():
            row = read(dst)
            assert row["tag"] == tag and row["name"] == name
            pieces.append(row)
            continue
        layer, suffix = name.split(".layers.")[1].split(".", 1)
        key = f"model.layers.{layer}.{suffix}.weight"
        with safe_open(model_path / index[key], framework="pt", device="cpu") as shard:
            weight = shard.get_tensor(key).to(torch.bfloat16)
        d = weight.shape[1]
        assert d % 256 == 0
        down = suffix == "mlp.down_proj"
        params = scales[int(layer)]
        st = torch.ones(d, dtype=weight.dtype) if down else params[suffix + ".text_smooth_scale"]
        wq = qw(weight * st).float()
        # Arrays store group-independent signal and the three width-specific squared residuals.
        values = np.zeros((2, 2, 4), dtype=np.float64)
        for mod, mode in enumerate(("image", "text")):
            actual = "text" if down else mode
            order = sd["mappings"][name][actual]
            scale = st if actual == "text" else params[suffix + ".vision_smooth_scale"]
            for half in range(2):
                group = records[half*64:(half+1)*64]
                z = torch.cat([r["activations"][name][r["image_mask"] if mod == 0 else ~r["image_mask"]] for r in group]) / scale
                zf = z.float()
                y = torch.nn.functional.linear(zf, wq)
                values[half, mod, 0] = y.double().square().sum().item()
                for j, size in enumerate(widths):
                    err = grouped(z, qm, order, size).float() - zf
                    proj = torch.nn.functional.linear(err, wq)
                    values[half, mod, j+1] = proj.double().square().sum().item()
        assert np.isfinite(values).all() and np.all(values[:,:,0] > 0)
        row = {"name": name, "tag": tag, "dim": d, "energies": values.tolist()}
        save(dst, row)
        pieces.append(row)
        print("measured", len(pieces), name, flush=True)
    dims = [r["dim"] for r in pieces]
    energies = np.array([r["energies"] for r in pieces])
    pooled = np.concatenate([energies, energies.sum(axis=1, keepdims=True)], axis=1)
    mse = pooled[:,:,:,1:] / pooled[:,:,:,:1]
    obj = mse.mean(axis=2)
    budget = sum(d//128 for d in dims)
    assert budget == reg["uniform128_budget"]
    fits = {}
    for etc, label in enumerate(("first64", "last64", "all128")):
        chosen, cost = solve_dp(dims, obj[:,etc,:], budget)
        scores = np.array([mse[i,:,:,widths.index(k)] for i,k in enumerate(chosen)]).mean(axis=0)
        fits[label] = {"groups": dict(zip(names, chosen)), "cost": cost, "mean_errors_by_half_and_modality": scores.tolist()}
    save(base / "widths.json", {"tag": tag, "budget": budget, "width_choices": widths,
        "mean_error_axes": ["first64,last64,all128", "image,text"], "fits": fits,
        "uniform_by_half_modality_width": mse.mean(axis=0).tolist()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["register", "capture", "solve"])
    a = p.parse_args()
    {"register": register, "capture": capture, "solve": solve}[a.stage]()
