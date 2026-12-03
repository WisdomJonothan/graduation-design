"""Evaluate group64 using the A4-calibrated MAS smoothing/CMC pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(model, modules, cache, mapping_path, manifest):
    from group_a4 import EnergyCollector
    from quantize.quantizer import CLIPMIN
    collector = EnergyCollector()
    hooks = []
    ranges = {}
    for name, module in modules:
        phase = [0]

        def reset(mod, args, phase=phase):
            phase[0] = 0

        def observe(quantizer, args, name=name, phase=phase):
            p = phase[0]
            phase[0] += 1
            if p not in (1, 2):
                return
            modality = "image" if p == 1 else "text"
            x = args[0]
            collector.update(name, modality, x)
            peak = x.detach().reshape(-1, x.shape[-1]).abs().amax(-1)
            dynamic_scale = peak / 7
            active = peak > 0
            stats = torch.stack([active.sum(), ((dynamic_scale < CLIPMIN) & active).sum(),
                                 (dynamic_scale > 1e4).sum(), (~torch.isfinite(peak)).sum()])
            key = name + ":" + modality
            ranges[key] = ranges.get(key, 0) + stats

        def finish(mod, args, result, phase=phase):
            assert phase[0] == 3

        hooks.extend([module.register_forward_pre_hook(reset), module.act_quantizer.register_forward_pre_hook(observe),
                      module.register_forward_hook(finish)])
    samples = torch.load(cache, map_location="cpu", weights_only=False)
    assert len(samples) == 128
    with torch.inference_mode():
        for i, sample in enumerate(samples):
            model(**{k: v.cuda() for k, v in sample.items() if isinstance(v, torch.Tensor)}, use_cache=False)
            print("calibration", i + 1, flush=True)
    for hook in hooks:
        hook.remove()
    mapping = collector.finalize([(n, m.in_features) for n, m in modules])
    stats = {k: v.cpu().tolist() for k, v in ranges.items()}
    assert len(mapping) == 252 and len(stats) == 504
    assert all(v[-1] == 0 for v in stats.values())
    assert all(torch.isfinite(m[k]).all() for m in mapping.values() for k in ["image_energy", "text_energy"])
    assert sum(m["image_samples"] == 0 for m in mapping.values()) == 36
    for name, item in mapping.items():
        assert (item["image_samples"] == 0) == name.endswith(".down_proj")
    metadata = {**manifest, "calibration_samples": 128, "calibration_cache": str(cache),
                "definition": "Same EnergyCollector and unmodified per-token W4A4 calibration path as A8-scale comparison.",
                "per_token_scale_audit_fields": ["active_rows", "below_scale_floor", "above_scale_ceiling", "nonfinite"],
                "per_token_scale_audit": stats}
    tmp = mapping_path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"metadata": metadata, "mappings": mapping}, tmp)
    mapping_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    tmp.replace(mapping_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--variant", choices=["calibrate", "group64", "shared", "modal"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root), str(root / "author/masquant")]
    os.environ.update(inference_mode="split_scales", DECODE_CACHE="1", EOS_BIAS="0", HF_HUB_OFFLINE="1")
    from group_a4 import install
    from quantize.int_linear import QuantLinear
    import main as author
    scales, = (root / "results/w4a4-work/training").rglob("mas_parameters.pth")
    cmc = root / "results/w4a4-work/cmc-rank02.pt"
    cache = root / "author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
    model_path = root / "models/Qwen2.5-VL-3B-Instruct"
    manifest = json.loads((args.work / "registered.json").read_text())["inputs"]
    assert str(scales) == manifest["scales"] and str(cmc) == manifest["cmc"]
    assert sha(scales) == manifest["scales_sha256"] and sha(cmc) == manifest["cmc_sha256"]
    mapping_path = args.work / "mapping.pt"
    args.output.mkdir(parents=True, exist_ok=False)

    def evaluate(llm, config, logger):
        model = llm.model.cuda().eval()
        modules = [(name, m) for name, m in model.named_modules() if isinstance(m, QuantLinear)]
        assert len(modules) == 252 and sum(m.Lv is not None for _, m in modules) == 216
        assert all(m.weight_quantizer.n_bits == m.act_quantizer.n_bits == 4 for _, m in modules)
        assert all(m.weight_quantizer.symmetric and m.act_quantizer.symmetric for _, m in modules)
        scales_per_token = sum(m.in_features // 64 for _, m in modules)
        assert scales_per_token == 13104
        details = {**manifest, "variant": args.variant, "weight_bits": 4, "activation_bits": 4,
                   "rank_ratio": 0.2, "cmc_count": 216, "quantized_projections": len(modules),
                   "per_token_group_scales": scales_per_token, "floating_dtype": str(model.dtype),
                   "eos_bias": 0, "max_new_tokens": 128}
        (args.output / "run.json").write_text(json.dumps(details, indent=2))
        if args.variant == "calibrate":
            return collect(model, modules, cache, mapping_path, details)
        mappings = None
        if args.variant != "group64":
            saved = torch.load(mapping_path, map_location="cpu", weights_only=True)
            assert all(saved["metadata"][k] == v for k, v in manifest.items())
            mappings = saved["mappings"]
        install(model, args.variant, mappings)
        plan = args.plan.resolve()
        (args.output / "evaluation-plan.json").write_bytes(plan.read_bytes())
        os.environ["STUDY_QUESTION_PLAN"] = str(plan)
        from textvqa_by_manifest import evaluate_model
        return evaluate_model(model_path, model, args.output, len(json.loads(plan.read_text())["original_doc_ids"]))

    author.evaluate = evaluate
    os.chdir(root / "author/masquant")
    sys.argv = ["infer_mas.py", "--model", str(model_path), "--net", "qwen2.5-vl-3b", "--mode", "infer",
                "--wbits", "4", "--abits", "4", "--quantize", "--LR", "--rank", ".2", "--quant_cmc", "0",
                "--scales_path", str(scales), "--save_low_rank_adapters", str(cmc),
                "--output_dir", str(args.output / "loader")]
    runpy.run_path(str(root / "author/masquant/infer_mas.py"), run_name="__main__")


if __name__ == "__main__":
    main()
