"""Preserve the author all-text prefill when all three modality masks are absent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch

project = Path.home() / "masquant-repro"
base = Path(__file__).resolve().parent
frozen = base.parent / "masquant-full-w4a4-20261201"
sys.path[:0] = [str(project), str(project / "author/masquant")]
import scienceqa_full_eval as entry
evaluate = entry.evaluate_model


def inputs(kwargs):
    keys = ["input_ids", "attention_mask", "pixel_values", "image_grid_thw", "second_per_grid_ts"]
    return {k: kwargs[k] for k in keys if k in kwargs}


def install(model, state):
    modules = [m for m in model.modules() if hasattr(m, "rotation_mode")]
    assert len(modules) == 252

    def normalize(module, args, kwargs):
        masks = args[1] if len(args) > 1 else kwargs.get("multi_modal_mask")
        absent = isinstance(masks, (tuple, list)) and len(masks) == 3 and all(mask is None for mask in masks)
        if state["count"] and args[0].shape[1] > 1:
            key = "three_none" if absent else ("no_argument" if masks is None else "populated")
            state["counts"][key] = state["counts"].get(key, 0) + 1
        if state["fix"] and absent:
            if len(args) > 1:
                return (args[0], None, *args[2:]), kwargs
            return args, {**kwargs, "multi_modal_mask": None}

    for module in modules:
        module.register_forward_pre_hook(normalize, with_kwargs=True)
    return modules


def compare(x, ref):
    err = (x - ref).norm() / ref.norm().clamp_min(1e-12)
    return {"relative_error": float(err), "cosine": float(torch.nn.functional.cosine_similarity(x, ref).mean()),
            "equal": torch.equal(x, ref)}


def dense_check(args):
    from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
    path = project / "models/Qwen2.5-VL-3B-Instruct"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, device_map={"":0},
                                                               attn_implementation="flash_attention_2").eval().cuda()
    native = model.generate
    for kind in ["text", "image"]:
        target = args.output / kind
        def trace(*pa, **kw):
            inp = inputs(kw)
            logits = model(**inp, use_cache=False).logits[:, -1].float().cpu()
            torch.save({"input_ids": inp["input_ids"].cpu(), "logits": logits}, target / "dense-last-logits.pt")
            return native(*pa, **kw)
        model.generate = trace
        evaluate(str(path), model, target, limit=1, subset=kind)


def strict_check(path, model, output, subset=None):
    state = {"fix": True, "count": False, "counts": {}}
    modules = install(model, state)
    original = model.generate
    with torch.inference_mode():
        for kind in ["text", "image"]:
            def trace(*pa, **kw):
                inp = inputs(kw)
                ref = torch.load(base / "dense-probes" / kind / "dense-last-logits.pt", weights_only=True)
                assert torch.equal(inp["input_ids"].cpu(), ref["input_ids"])
                def logits(mode, corrected):
                    state["fix"] = corrected
                    for module in modules:
                        module.rotation_mode = mode
                    return model(**inp, use_cache=False).logits[:, -1].float().cpu()
                plain = logits("plain", False)
                old = logits("unquant", False)
                state["counts"] = {}
                state["count"] = True
                corrected = logits("unquant", True)
                state["count"] = False
                report = {"counts": state["counts"], "dense_vs_plain": compare(plain, ref["logits"]),
                          "old_vs_plain": compare(old, plain), "fixed_vs_plain": compare(corrected, plain)}
                result_path = output / ("comparison-" + kind + ".json")
                result_path.write_text(json.dumps(report, indent=2))
                assert report["dense_vs_plain"]["relative_error"] < .05
                assert report["fixed_vs_plain"]["relative_error"] < .05
                assert torch.isfinite(corrected).all()
                for module in modules:
                    module.rotation_mode = "quant"
                if kind == "image":
                    assert not state["counts"].get("three_none", 0)
                    state["fix"] = False
                    old_ids = original(*pa, **kw)
                    state["fix"] = True
                    new_ids = original(*pa, **kw)
                    report["image_output_ids_identical"] = torch.equal(old_ids, new_ids)
                    result_path.write_text(json.dumps(report, indent=2))
                    assert report["image_output_ids_identical"]
                    return new_ids
                assert state["counts"].get("three_none", 0) > 0
                return original(*pa, **kw)
            model.generate = trace
            evaluate(path, model, output / kind, limit=1, subset=kind)
    (output / "validated.json").write_text(json.dumps({"script_sha256": digest(__file__)}))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_full(path, model, output, subset=None):
    assert json.loads((base / "strict-probes/validated.json").read_text())["script_sha256"] == digest(__file__)
    install(model, {"fix":True, "count":False})
    (output / "repair-manifest.json").write_text(json.dumps({
        "script_sha256": digest(__file__), "scope": "All-None modality tuple follows the release text-only branch."}))
    return evaluate(path, model, output, subset=subset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dense-probe", "strict-probe", "strict-full"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["SCIENCEQA_RUN_ID"] = args.phase + "-text-mask-20261202"
    if args.phase == "dense-probe":
        with torch.inference_mode():
            dense_check(args)
    else:
        entry.evaluate_model = strict_check if args.phase == "strict-probe" else strict_full
        sys.argv = ["extended_textvqa.py", "--method", "rotate-calA4-bound7", "--task", "scienceqa",
                    "--plan", str(frozen/"scienceqa-plan.json"), "--output", str(args.output)]
        runpy.run_path(str(project/sys.argv[0]), run_name="__main__")
