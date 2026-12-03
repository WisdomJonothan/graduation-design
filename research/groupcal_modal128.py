"""Evaluate inference-only modality ordering after original-initialization contiguous64 A4 calibration."""

import argparse
from contextlib import ExitStack
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch


STAGE = Path("/homeB/wujiaheng/masquant-groupcal-modal-20261203")
TRAIN = STAGE.parent / "masquant-train-group64-20261203"
EQUAL_STAGE = "masquant-equal-a4-20261203"
SCALES = "016ad05a908dfb8f57b08aaeb9a42a1f4b34b3fbd82d834257e7aff2a2f835f7"
CMC = "8cd560fd5613cc0f23a3d9ec5196f1cfa6fa46e406c423f8510a5828c173094a"
WHITE = "300b962ea37591b5d42482edf275f0e72ea27718862ce1019ff65671a628a529"
COLLECT = "479b84444763f9f5b2c6bc294496e430248c64974efc971746278ec659c1992a"
CONTIG = "94e7ca52d26fd04561237ff4a614c2ecb2a6cfd2ef830984a2ac37a05bbc6c1e"
SCOPE = "Training contiguous W4A4 width 64; modality-sorted W4A4 width 64 at evaluation only."
SAMPLING = "Original masked per-modality pre-quantizer energies, sampled in the ungrouped W4A4 inference graph at rank .2."


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inspect_order(entries, shapes):
    """Validate each saved permutation against its own energy and verify the down-projection fallback."""
    require(set(entries) == set(shapes), "Order map must cover all decoder projections")
    different = 0
    expected_bytes = 0
    for name, (_, width) in shapes.items():
        entry = entries[name]
        down = name.endswith(".down_proj")
        require(0 < entry["text_samples"] <= 128 and ((entry["image_samples"] == 0) if down
                else (0 < entry["image_samples"] <= 128)), f"Missing calibration modality at {name}")
        for mode in ("text", "image"):
            energy, order = entry[mode + "_energy"], entry[mode]
            require(energy.shape == order.shape == (width,) and torch.isfinite(energy).all() and
                    (energy >= 0).all() and energy.max() > 0 and order.dtype == torch.int64 and
                    torch.equal(order, torch.argsort(energy, descending=True, stable=True)),
                    f"Invalid {mode} channel-energy order at {name}")
        separate = not torch.equal(entry["image"], entry["text"])
        if down:
            require(not separate and torch.equal(entry["image_energy"], entry["text_energy"]),
                    f"Unmasked down_proj must inherit the text ordering at {name}")
        different += int(separate)
        # eval_budget.configure keeps one order+inverse pair when the two orders are identical.
        expected_bytes += (2 + 2 * int(separate)) * width * 8
    require(different > 0, "Both modalities have identical orders everywhere")
    return {"differing_projection_orders": different, "down_text_fallback": 36,
            "logical_two_modal_forward_index_bytes": 16 * sum(k for _, k in shapes.values()),
            "logical_two_modal_forward_inverse_bytes": 32 * sum(k for _, k in shapes.values()),
            "expected_live_index_storage_bytes": expected_bytes}


def runtime_order_bytes(modules):
    """Count unique int64 order and inverse storages held in the installed activation forwards."""
    storage = {}
    for name, module in modules:
        capture = inspect.getclosurevars(module.act_quantizer.forward.__func__).nonlocals
        keys = [k for k in ("text_order", "text_configuration", "image_configuration") if k in capture]
        require(set(keys) in ({"text_order"}, {"text_configuration", "image_configuration"}),
                f"Unexpected installed grouped-forward bindings at {name}")
        for key in keys:
            for value in capture[key]:
                if torch.is_tensor(value):
                    require(value.ndim == 1 and value.dtype == torch.int64, "Unexpected order tensor")
                    block = value.untyped_storage()
                    storage[(value.device, block.data_ptr())] = block.nbytes()
    return sum(storage.values())


def inputs(stage, training, project):
    require(stage != training and stage.parent == training.parent, "Use a separate sibling experiment stage")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(training))
    import eval_train_contiguous64_128 as control

    require(control.digest(Path(control.__file__)) == CONTIG, "Unexpected frozen verification code")
    dependencies = control.deps(stage)
    from qwen_vl_layout import projection_shapes, scale_counts

    source, files = control.verified_artifacts(training, project)
    require((source["scales_sha256"], source["cmc_sha256"], source["white_sha256"]) == (SCALES, CMC, WHITE),
            "Expected the verified native group64 A4 smoothing and its own whitening/CMC")
    plan = stage.parent / "masquant-replication128-20261201/plan.json"
    control.load_plan(plan)
    model = project / "models" / control.MODEL
    cache = project / f"author/masquant/cache/dataloader_{control.MODEL}_text-vision_128.cache"
    trace_path = training / "fit/widths.json"
    fit = control.read(trace_path)
    trace = fit["trace_config"]
    require(Path(trace["cache"]) == cache and Path(trace["model"]) == model and
            trace["model_config"] == control.read(model / "config.json") and
            fit["scale_sha256"] == SCALES and fit["cmc_sha256"] == CMC and
            control.digest(cache) == control.CACHE_SHA, "Wrong calibration or model metadata")
    shapes = projection_shapes(trace["model_config"])
    require(len(shapes) == 252 and scale_counts(shapes)[64] == 13104, "Wrong 3B geometry")
    info = {"scope": SCOPE, "training_activation_order": "contiguous", "inference_activation_order": "modal",
            "order_sampling_graph": SAMPLING, "order_samples": 128, "order_seed": 2,
            "smoothing_sha256": SCALES, "cmc_sha256": CMC, "white_sha256": WHITE,
            "scales_per_token": 13104, "cmc_mother_ratio": .2, "training_stage": str(training),
            "training_registration_sha256": source["training_registration_sha256"],
            "cmc_manifest_sha256": source["cmc_manifest_sha256"], "cache": str(cache), "cache_sha256": control.CACHE_SHA,
            "plan_sha256": control.PLAN_SHA, "trace_manifest": str(trace_path), "trace_manifest_sha256": control.digest(trace_path),
            "evaluation_dependencies": dependencies, "wrapper_sha256": control.digest(Path(__file__))}
    return control, info, files, shapes, model, plan


def prepare_order(stage, project, cap, control, info, files, shapes, model):
    collector = stage.parent / EQUAL_STAGE / "prepare_matching_order.py"
    require(control.digest(collector) == COLLECT, "Original energy collector differs")
    work = stage / "ordering"
    work.mkdir(exist_ok=False)
    src = collector.read_text(encoding="utf8")
    # Reuse the frozen collector and its exact arithmetic. Change only its stale scope,
    # author workdir, and before/after observation of the existing energy collector.
    replacements = {
        "Group64 manifest for the separate equal-loss checkpoint, no adaptive width allocation": SCOPE,
        "os.chdir(source.parent)": "os.chdir(work)",
        "from group_a4 import EnergyCollector": "from group_a4 import EnergyCollector as OriginalCollector\n    EnergyCollector = checked_collector(OriginalCollector)",
        "stats, handles = EnergyCollector(), []": "check_native_graph(modules, QuantLinear)\n        stats, handles = EnergyCollector(), []",
    }
    for old, new in replacements.items():
        require(src.count(old) == 1, "Unexpected matching-order source")
        src = src.replace(old, new)

    def check_native_graph(modules, quantlinear):
        require(Path(inspect.getfile(quantlinear)).resolve() == (project / "author/masquant/quantize/int_linear.py").resolve()
                and not hasattr(sys.modules[quantlinear.__module__], "quantize_activation"),
                "Training overlay must not participate in inference")
        control.audit_modules(list(modules.items()), shapes, .2)
        require(all("forward" not in vars(m.act_quantizer) and not m.act_quantizer._forward_pre_hooks
                    for m in modules.values()), "Ordering must reproduce the original ungrouped collection graph")

    def checked_collector(original):
        class Checked(original):
            def __init__(self):
                super().__init__()
                self.bad = {}

            def update(self, name, modality, value):
                key = (name, modality)
                invalid = ~torch.isfinite(value).all()
                if key in self.bad:
                    self.bad[key].logical_or_(invalid)
                else:
                    self.bad[key] = invalid
                return super().update(name, modality, value)

            def finalize(self, names):
                require(len(self.bad) == 504, "Some modality/projection inputs were not observed")
                flags = torch.stack(tuple(self.bad.values())).cpu().tolist()
                failed = [k for k, flag in zip(self.bad, flags) if flag]
                require(not failed, f"Nonfinite calibration features: {failed}")
                return super().finalize(names)

        return Checked

    argv = [str(collector), "--root", str(project), "--work", str(work), "--model", str(model),
            "--scales", str(files["scales"]), "--cmc", str(files["cmc"]), "--cache", info["cache"],
            "--trace-manifest", info["trace_manifest"], "--gpu-cap-mib", str(cap)]
    # The author imports stream_mas from work.parent.parent's historical sibling directory.
    sys.path.insert(0, str(stage.parent / "masquant-stream-infer-20261201"))
    scope = {"__name__": "__main__", "__file__": str(collector),
             "checked_collector": checked_collector, "check_native_graph": check_native_graph}
    with patch.object(sys, "argv", argv):
        exec(compile(src, str(collector), "exec"), scope)
    mapping_path = work / "mapping.pt"
    fit_path = work / "fit-population/widths.json"
    saved = torch.load(mapping_path, map_location="cpu", weights_only=True)
    metadata = saved["metadata"]
    fit = control.read(fit_path)
    require(metadata["scale_sha256"] == SCALES and Path(metadata["cmc"]) == files["cmc"] and
            Path(metadata["scale_source"]) == files["scales"] and Path(metadata["calibration_cache"]) == Path(info["cache"]) and
            metadata["samples"] == 128 and metadata["seed"] == 2 and fit["scope"] == SCOPE and
            fit["mapping_sha256"] == control.digest(mapping_path) and fit["scale_sha256"] == SCALES and
            fit["scale_budget"] == 13104, "New modality ordering has incorrect provenance")
    costs = inspect_order(saved["mappings"], shapes)
    marker = {**info, **costs, "verified": True, "mapping": str(mapping_path),
              "mapping_file_bytes_including_energies": mapping_path.stat().st_size,
              "mapping_sha256": fit["mapping_sha256"], "widths": str(fit_path), "widths_sha256": control.digest(fit_path),
              "collector_sha256": COLLECT, "collector_inputs_finite": True}
    control.write_new(stage / "modal-order-done.json", marker)


def evaluate(stage, training, project, ratio, out, cap, control, info, files, shapes, model, plan):
    require(out.parent == stage and not out.exists(), "Pilot requires a new output in the independent modal stage")
    marker = control.read(stage / "modal-order-done.json")
    require(marker["verified"] and all(marker[k] == v for k, v in info.items()), "Ordering stage provenance changed")
    work = stage / "ordering"
    mapping = work / "mapping.pt"
    widths = work / "fit-population/widths.json"
    require(control.digest(mapping) == marker["mapping_sha256"] and control.digest(widths) == marker["widths_sha256"],
            "Completed ordering files changed")
    reference = training / ("pilot-r02" if ratio == .2 else "pilot-r005")
    control_result = control.read(reference / "contiguous64-eval-done.json")
    require(control_result["verified"] and control_result["smoothing_sha256"] == SCALES and
            control_result["rank_ratio"] == ratio and control_result["cmc_sha256"] == CMC and
            control_result["input_tensor_trace_sha256"] == control.digest(reference / "input_tensor_trace.jsonl"),
            "Missing matched contiguous arm")
    sys.path.insert(0, str(stage.parent / "masquant-stream-infer-20261201"))
    import eval_budget as base

    original_configure, original_write = base.configure, base.write_json
    live = {}
    plan_data = control.load_plan(plan)

    def configure(lmm, selected, entries, expected, geometry, **kw):
        from quantize.int_linear import QuantLinear

        require(not live and geometry == shapes and selected == dict.fromkeys(shapes, 64) and
                expected == 13104 and kw == {"separate_orders": True}, "Expected one modal64 configuration")
        require(Path(inspect.getfile(QuantLinear)).resolve() == (project / "author/masquant/quantize/int_linear.py").resolve()
                and not hasattr(sys.modules[QuantLinear.__module__], "quantize_activation"), "Training overlay in evaluation")
        mods = [(n, m) for n, m in lmm.named_modules() if isinstance(m, QuantLinear)]
        live.update(control.audit_modules(mods, shapes, ratio))
        require(all("forward" not in vars(m.act_quantizer) and not m.act_quantizer._forward_pre_hooks for n, m in mods),
                "Activation quantizer already wrapped")
        costs = inspect_order(entries, shapes)
        require(all(marker[k] == v for k, v in costs.items()), "Loaded mapping does not match certified ordering")
        mods = original_configure(lmm, selected, entries, expected, geometry, **kw)
        live["runtime_order_inverse_storage_bytes"] = runtime_order_bytes(mods)
        require(live["runtime_order_inverse_storage_bytes"] == costs["expected_live_index_storage_bytes"],
                "Installed order/inverse storages disagree with the certified channel orders")
        return mods

    def write(path, record):
        if path.name in ("budget-run.json", "done.json"):
            require(record["method"] == "group64-modal" and record["rank_ratio"] == ratio and
                    record["eos_bias"] == 0 and record["max_new_tokens"] == 128 and record["dtype"] == "torch.bfloat16" and
                    record["width_map_sha256"] == marker["widths_sha256"] and record["mapping_sha256"] == marker["mapping_sha256"] and
                    record["smoothing_sha256"] == SCALES and record["cmc_bf16_bytes"] == live["cmc_bf16_bytes"] and
                    record["scales_per_token"] == live["scales_per_token"] and record["fast_decode"]["passed"] and
                    not record["fast_decode"]["mismatches"] and
                    all(record["smoke"][key]["projections"] == 252 for key in ("image_text", "text_only")),
                    "Runtime or generation verification differs from the scheduled arm")
            record = {**record, **live, **info, "activation_order": "modal", "cmc_rank_strategy": "uniform",
                      "mapping_file_bytes_including_energies": marker["mapping_file_bytes_including_energies"],
                      "order_source_manifest_sha256": control.digest(stage / "modal-order-done.json")}
        original_write(path, record)
        if path.name == "budget-run.json":
            import textvqa_by_manifest as formal
            original = formal.evaluate_model

            def traced(model_path, lmm, output, limit):
                require(model_path == model and output == out, "Unexpected formal evaluation target")
                return control.trace_formal_inputs(original, formal.adapter.LMMClass, model_path, lmm, output, limit, plan_data)

            hooks.enter_context(patch.object(formal, "evaluate_model", traced))

    def isolated(source):
        require(Path(source).resolve() == (project / "author/masquant").resolve(), "Unexpected author entry")
        os.chdir(out)

    argv = ["eval_budget.py", "--root", str(project), "--work", str(work), "--fit-dir", "fit-population",
            "--method", "group64-modal", "--rank", str(ratio), "--scales", str(files["scales"]), "--cmc", str(files["cmc"]),
            "--mapping", str(mapping), "--dataset", "textvqa", "--plan", str(plan), "--output", str(out),
            "--gpu-cap-mib", str(cap), "--fast-decode", "--verify"]
    with (ExitStack() as hooks, patch.object(base, "configure", configure), patch.object(base, "write_json", write),
          patch.object(base, "os", SimpleNamespace(environ=os.environ, chdir=isolated)), patch.object(sys, "argv", argv)):
        base.main()
    result = control.read(out / "done.json")
    summary = control.check_results(out, plan)
    require(result["failures"] == 0 and control.read(out / "summary.json")["execution"]["model"] == str(model),
            "Wrong formal evaluation model or failed questions")
    # Compare values, so serialization whitespace or field order cannot change equality.
    tensor_trace = "input_tensor_trace.jsonl"
    def rows(folder):
        return [json.loads(line) for line in (folder / tensor_trace).read_text().splitlines()]
    require(rows(out) == rows(reference), "Actual per-question input tensors differ from the same-rank contiguous arm")
    control.write_new(out / "modal-eval-done.json", {**result, **summary, "verified": True,
                      "matches_contiguous_input_tensors": 128, "input_tensor_trace_sha256": control.digest(out / tensor_trace),
                      "evaluation_token_trace_sha256": control.digest(out / "token_trace.jsonl"),
                      "per_question_scores_sha256": control.digest(out / "per_question_scores.jsonl")})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    order, run = sub.add_parser("order"), sub.add_parser("eval")
    for p in (order, run):
        p.add_argument("--stage", type=Path, default=STAGE)
        p.add_argument("--training-stage", type=Path, default=TRAIN)
        p.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
        p.add_argument("--gpu-cap-mib", type=int, required=True)
    run.add_argument("--rank", type=float, choices=(.2, .05), required=True)
    run.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    stage, training, root = (p.resolve() for p in (args.stage, args.training_stage, args.root))
    torch.set_num_threads(4)
    require(args.gpu_cap_mib > 0 and torch.cuda.device_count() == 1, "Expose only the leased GPU")
    control, info, files, shapes, model, plan = inputs(stage, training, root)
    if args.mode == "order":
        prepare_order(stage, root, args.gpu_cap_mib, control, info, files, shapes, model)
    else:
        evaluate(stage, training, root, args.rank, args.output.resolve(), args.gpu_cap_mib,
                 control, info, files, shapes, model, plan)


if __name__ == "__main__":
    main()
