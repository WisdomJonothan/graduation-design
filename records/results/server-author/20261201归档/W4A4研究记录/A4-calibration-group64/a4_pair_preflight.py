"""Check paired checkpoints and native/group64 scale range on saved BF16 calibration inputs."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import torch

root = Path.home() / "masquant-repro"
work = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "author/masquant"))
from quantize.quantizer import CLIPMIN

torch.set_num_threads(6)
source = root / "results/w4a4-diagnosis16"
model = root / "models/Qwen2.5-VL-3B-Instruct"
image_token = json.loads((model / "config.json").read_text())["image_token_id"]
report = {"scope": "Clean BF16 prefill inputs from first 16 calibration examples, 28 projections in blocks 0-3; compare paired MAS scales/CMC. Count scale clipping across active token/group rows.",
          "scale_clip_bounds": [CLIPMIN, 1e4], "per_token_dynamic_divisor": 7, "checkpoints": {}}
for bits in (4, 8):
    checkpoint = root / f"results/w4a{bits}-work"
    scale_file, = (checkpoint / "training").rglob("mas_parameters.pth")
    scales = torch.load(scale_file, map_location="cpu", weights_only=True)
    factors = torch.load(checkpoint / "cmc-rank02.pt", map_location="cpu", weights_only=True, mmap=True)["vision"]
    ranks = Counter()
    storage = 0
    for name, record in factors.items():
        left, right, rank = record["L"], record["R"], record["rank"]
        assert left.dtype == right.dtype == torch.float64
        assert rank == left.shape[1] == right.shape[0]
        assert torch.isfinite(left).all() and torch.isfinite(right).all()
        ranks[rank] += 1
        storage += left.numel() + right.numel()
    assert ranks == {409: 144, 51: 72} and storage == 513552384 and len(scales) == 36
    all_scales = torch.cat([v.flatten().float() for block in scales.values() for k, v in block.items()
                            if k.endswith((".text_smooth_scale", ".vision_smooth_scale"))])
    assert torch.isfinite(all_scales).all() and all_scales.abs().min() > 0
    counts = defaultdict(lambda: Counter())
    for i in range(16):
        captured = torch.load(source / f"reference-{i}.pt", map_location="cpu", weights_only=True)
        positions = json.loads((source / f"bf16-sample-{i}.json").read_text())["selected_positions"]
        mask = captured["input_ids"][0, positions] == image_token
        for name, x in captured.items():
            if not name.startswith("input:"):
                continue
            layer, suffix = name.split(".layers.")[1].split(".", 1)
            for modality in ("image", "text"):
                sel = x[mask if modality == "image" else ~mask]
                scale = 1 if suffix == "mlp.down_proj" else scales[int(layer)][suffix + "." +
                    ("vision" if modality == "image" else "text") + "_smooth_scale"]
                scaled = sel / scale
                for variant, width in [("per_token", x.shape[-1]), ("group64", 64)]:
                    peaks = scaled.reshape(-1, width).abs().amax(-1)
                    dyn = peaks / 7
                    tally = counts[f"{modality}.{variant}"]
                    tally["rows"] += peaks.numel()
                    tally["inactive_zero"] += int((peaks == 0).sum())
                    tally["nonfinite"] += int((~torch.isfinite(dyn)).sum())
                    tally["positive_below_floor"] += int(((peaks > 0) & (dyn < CLIPMIN)).sum())
                    tally["above_ceiling"] += int((dyn > 1e4).sum())
    report["checkpoints"][f"calA{bits}"] = {"cmc_ranks": ranks, "cmc_entries": storage,
        "active_smoothing_entries": all_scales.numel(),
        "smoothing_abs_min_median_max": [float(all_scales.abs().min()), float(all_scales.abs().median()),
                                         float(all_scales.abs().max())], "ranges": counts}
(work / "pair-preflight.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2))
