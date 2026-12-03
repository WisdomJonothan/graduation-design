"""Matched Qwen2.5-VL-3B RTN controls using the same MASQuant simulator as group64."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from qwen_vl_layout import PROJECTIONS, projection_shapes, scale_counts


ARMS = ("w4a16", "contiguous64", "modal64")
SUFFIXES = ("all_in_one", "text", "vision", "audio")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, record):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def neutral_scales(template, shapes):
    if set(template) != set(range(36)) or len(shapes) != 252:
        raise ValueError("Expected the 36-layer VL-3B scales template")
    expected = {f"{suffix}.{modality}_smooth_scale" for suffix in PROJECTIONS
                if suffix != "mlp.down_proj" for modality in SUFFIXES}
    result = {}
    for layer, tensors in template.items():
        if set(tensors) != expected:
            raise ValueError(f"Unexpected scale tensors at layer {layer}")
        result[layer] = {}
        for key, t in tensors.items():
            name = f"model.language_model.layers.{layer}.{key.rsplit('.', 1)[0]}"
            if t.ndim != 1 or t.numel() != shapes[name][1] or not t.is_floating_point():
                raise ValueError(f"Unexpected scale dimensions or dtype: {name}")
            result[layer][key] = torch.ones_like(t, device="cpu")
    return result


def zero_bank(shapes):
    return {"vision": {name: {"L": torch.empty((inputs, 0), dtype=torch.bfloat16),
                              "R": torch.empty((0, outputs), dtype=torch.bfloat16)}
                       for name, (outputs, inputs) in shapes.items() if not name.endswith(".down_proj")}}


def prepare(args):
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    trace = read(args.trace_manifest)["trace_config"]
    model = Path(trace["model"])
    shapes = projection_shapes(trace["model_config"])
    if shapes != projection_shapes(read(model / "config.json")) or scale_counts(shapes)[64] != 13104:
        raise ValueError("Unexpected 3B trace or model geometry")
    scales, cmc, identity = [work / "rtn-assets" / filename for filename in
                             ("ones.pt", "zero-cmc.pt", "identity.pt")]
    signature = {"template_sha256": checksum(args.template_scales),
                 "trace_manifest_sha256": checksum(args.trace_manifest)}
    registration = scales.parent / "manifest.json"
    if not registration.exists():
        template = torch.load(args.template_scales, map_location="cpu", weights_only=True)
        with TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp) / "assets"
            stage.mkdir()
            torch.save(neutral_scales(template, shapes), stage / scales.name)
            bank = zero_bank(shapes)
            assert len(bank["vision"]) == 216
            torch.save(bank, stage / cmc.name)
            hashes = {"scales_sha256": checksum(stage / scales.name), "cmc_sha256": checksum(stage / cmc.name)}
            mappings = {}
            for name, (_, inputs) in shapes.items():
                order = torch.arange(inputs, dtype=torch.int64)
                mappings[name] = {"text": order, "image": order}
            metadata = {"scale_sha256": hashes["scales_sha256"], "cmc": str(cmc), "kind": "RTN identity"}
            torch.save({"mappings": mappings, "metadata": metadata}, stage / identity.name)
            save(stage / "manifest.json", {**signature, **hashes, "identity_sha256": checksum(stage / identity.name),
                 "learned_smoothing": False, "zero_rank_slots": 216, "cmc_bf16_bytes": 0})
            stage.rename(scales.parent)
    frozen = read(registration)
    if any(frozen[k] != v for k, v in signature.items()):
        raise ValueError("Existing RTN assets came from different inputs")
    for path, key in ((scales, "scales_sha256"), (cmc, "cmc_sha256"), (identity, "identity_sha256")):
        if checksum(path) != frozen[key]:
            raise ValueError(f"Existing RTN artifact hash changed: {path}")
    fit = {"trace_config": trace, "scale_sha256": frozen["scales_sha256"], "mapping_sha256": frozen["identity_sha256"],
           "scale_budget": 13104, "methods": {}, "scope": "RTN contiguous64 identity ordering, no learned widths"}
    width_path = work / "fit/widths.json"
    width_path.parent.mkdir(exist_ok=True)
    if width_path.exists() and read(width_path) != fit:
        raise ValueError("Existing contiguous fit belongs to a different experiment")
    if not width_path.exists():
        save(width_path, fit)
    print(registration)


def validate_units(modules, bits):
    for name, module in modules:
        if not all(torch.all(s == 1).item() for s in (module.text_smooth_scale, module.vision_smooth_scale,
                                                      module.audio_smooth_scale)):
            raise ValueError(f"Learned smoothing leaked into RTN: {name}")
        wq, aq = module.weight_quantizer, module.act_quantizer
        if not (wq.n_bits == 4 and wq.symmetric and wq.dynamic_method == "per_channel" and not wq.group_size
                and not wq.lwc and wq.enable and aq.n_bits == 4 and aq.enable and aq.symmetric
                and aq.dynamic_method == "per_token" and module.q_weight.shape == (module.out_features, module.in_features)
                and module.q_weight.dtype == torch.bfloat16):
            raise ValueError(f"Wrong weight or activation quantizer at {name}")
        if module.La is not None or module.Ra is not None:
            raise ValueError(f"Unexpected audio compensation at {name}")
        if name.endswith(".down_proj"):
            if module.Lv is not None or module.Rv is not None:
                raise ValueError(f"Unexpected down-projection factors: {name}")
        elif (module.Lv.shape != (module.in_features, 0) or module.Rv.shape != (0, module.out_features)):
            raise ValueError(f"Expected rank-zero visual placeholders: {name}")
        if bits == 16:
            aq.change_n_bits(16)


def collect(args):
    """Use the existing collector with neutral inputs, and label the resulting mapping as RTN."""
    import prepare_matching_order as collector

    work = args.work.resolve()
    data = read(args.trace_manifest)["trace_config"]
    assets = work / "rtn-assets"
    frozen = read(assets / "manifest.json")
    if checksum(args.trace_manifest) != frozen["trace_manifest_sha256"]:
        raise ValueError("Ordering calibration requires the frozen trace")
    for filename, key in (("ones.pt","scales_sha256"), ("zero-cmc.pt","cmc_sha256")):
        if checksum(assets / filename) != frozen[key]:
            raise ValueError(f"RTN asset changed before ordering: {filename}")
    cmd = ["prepare_matching_order.py", "--root", str(args.root.resolve()), "--work", str(work),
           "--model", data["model"], "--scales", str(assets / "ones.pt"), "--cmc", str(assets / "zero-cmc.pt"),
           "--cache", data["cache"], "--trace-manifest", str(args.trace_manifest.resolve()),
           "--gpu-cap-mib", str(args.gpu_cap_mib)]
    with patch.object(sys, "argv", cmd):
        collector.main()
    path = work / "fit-population/widths.json"
    fit = read(path)
    fit["scope"] = "RTN modality ordering collected on the frozen 128 calibration examples; fixed width 64"
    if checksum(work / "mapping.pt") != fit["mapping_sha256"] or fit["scale_sha256"] != frozen["scales_sha256"]:
        raise ValueError("Order collector produced unexpected metadata")
    save(path, fit)
    marker = work / "ordering-done.json"
    info = read(marker)
    assert info.pop("cmc_projections") == 216 and info["projections"] == 252
    save(marker, {**info, "method": "RTN", "calibration_examples": 128, "cmc_projections": 0,
                  "zero_rank_loader_slots": 216, "cmc_bf16_bytes": 0, "mapping_sha256": fit["mapping_sha256"]})


def evaluate(args):
    import eval_budget as base

    work = args.work.resolve()
    assets = work / "rtn-assets"
    frozen = read(assets / "manifest.json")
    scales, cmc = assets / "ones.pt", assets / "zero-cmc.pt"
    if checksum(scales) != frozen["scales_sha256"] or checksum(cmc) != frozen["cmc_sha256"]:
        raise ValueError("RTN artifact mismatch")
    modal = args.arm == "modal64"
    folder = "fit-population" if modal else "fit"
    mapping = work / "mapping.pt" if modal else assets / "identity.pt"
    if modal:
        order_meta = read(work / "ordering-done.json")
        assert order_meta["method"] == "RTN" and order_meta["calibration_examples"] == 128
        expected_mapping = order_meta["mapping_sha256"]
    else:
        expected_mapping = frozen["identity_sha256"]
    if checksum(mapping) != expected_mapping:
        raise ValueError("Unexpected RTN mapping")
    plan_path = args.plan.resolve()
    plan = read(plan_path)
    if len(plan["original_doc_ids"]) != 128 or len(set(plan["question_ids"])) != 128:
        raise ValueError("Requires the frozen 128-question TextVQA development manifest")
    bits = 16 if args.arm == "w4a16" else 4
    original_configure, original_write = base.configure, base.write_json
    live_count = 0

    def configure(*values, **kwargs):
        nonlocal live_count
        modules = original_configure(*values, **kwargs)
        validate_units(modules, bits)
        if len(modules) != 252 or sum(module.Lv is not None for _, module in modules) != 216:
            raise ValueError("Incorrect RTN projection coverage")
        live_count = len(modules)
        return modules

    def write(path, record):
        if path.name in ("budget-run.json", "done.json"):
            assert live_count == 252 and record["cmc_bf16_bytes"] == 0 and record["scales_per_token"] == 13104
            record = {**record, "method": "RTN", "arm": args.arm, "mode": f"W4A{bits} simulated",
                      "original_weight_quantization": "author symmetric per-output W4; unit smooth scales",
                      "weight_bits": 4, "activation_bits": bits, "learned_smoothing": False,
                      "rank_ratio": 0.0, "actual_cmc_rank": 0, "cmc": None, "cmc_projections": 0,
                      "zero_rank_loader_slots": 216, "scales_per_token": 0 if bits == 16 else 13104,
                      "activation_group_width": None if bits == 16 else 64,
                      "activation_order": "per-modality" if modal else "identity",
                      "decoder_quantized_linear_layers": 252, "plan_sha256": checksum(plan_path),
                      "neutral_assets": str(assets / "manifest.json"), "frozen_mappings": str(mapping),
                      "scope": "Same floating vision tower, LM head and attention operations as MASQuant."}
        original_write(path, record)

    cmd = ["eval_budget.py", "--root", str(args.root.resolve()), "--work", str(work), "--fit-dir", folder,
           "--method", "group64-modal" if modal else "group64-text", "--scales", str(scales), "--cmc", str(cmc),
           "--mapping", str(mapping), "--dataset", "textvqa", "--plan", str(plan_path),
           "--output", str(args.output.resolve()), "--fast-decode", "--verify", "--gpu-cap-mib", str(args.gpu_cap_mib)]
    with patch.object(base, "configure", configure), patch.object(base, "write_json", write), patch.object(sys, "argv", cmd):
        base.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--template-scales", type=Path, required=True)
    collect_parser = sub.add_parser("collect")
    eval_parser = sub.add_parser("eval")
    for target in (prepare_parser, collect_parser, eval_parser):
        target.add_argument("--work", type=Path, required=True)
    for target in (prepare_parser, collect_parser):
        target.add_argument("--trace-manifest", type=Path, required=True)
    for target in (collect_parser, eval_parser):
        target.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
        target.add_argument("--gpu-cap-mib", type=int, default=11500)
    eval_parser.add_argument("--arm", choices=ARMS, required=True)
    eval_parser.add_argument("--plan", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "collect": collect, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
