"""Run the matched original-CMC or output-feedback TextVQA-128 pilot from frozen A8 assets."""

import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch


STAGE = Path("/homeB/wujiaheng/masquant-output-feedback128-20261203")
SCALE = "7ba53f1ef4f3c5d0aa110c1a8099013eee114a3caf1c64613babdde8c973d638"
CMC = "2b7be8e1e61d7910459f3eaa31683671bda33a925aad2dea3afa9e8280d65412"
MAPPING = "bfb7e957e77d7289ac10be18878dd0dac8a50ba5e6ddf66e27c6d9ac75148621"
WIDTHS = "809c7ab18dd56b1b4b8a80ab7dca5da7fa607e337a8bf00f1b10ca0afd2ebf7f"
CONTROL = "94e7ca52d26fd04561237ff4a614c2ecb2a6cfd2ef830984a2ac37a05bbc6c1e"
NBYTES = 262545408
RATIO = 0.05


def require(value, reason):
    if not value:
        raise ValueError(reason)


def dependencies(stage):
    # The original 128 harness and streaming decode helpers are shared read-only.
    sys.path.extend(
        str(stage.parent / d)
        for d in (
            "masquant-train-group64-20261203",
            "masquant-equal-a4-20261203",
            "masquant-budget-20261202",
            "masquant-stream-infer-20261201",
        )
    )
    import eval_train_contiguous64_128 as control
    import eval_budget as base
    import feedback_cmc_runtime as runtime

    require(
        control.digest(Path(control.__file__)) == CONTROL
        and Path(runtime.__file__).resolve() == stage / "feedback_cmc_runtime.py",
        "Wrong formal-evaluation harness or intervention runtime",
    )
    return control, base, runtime


def sources(stage, project, control):
    from qwen_vl_layout import projection_shapes, scale_counts

    budget = stage.parent / "masquant-budget-20261202"
    reference = budget / "group64-modal-rank.05-128"
    model = project / "models" / control.MODEL
    author = project / "author/masquant"
    cache = author / f"cache/dataloader_{control.MODEL}_text-vision_128.cache"
    plan = stage.parent / "masquant-replication128-20261201/plan.json"
    cmc = project / "results/w4a8-work/cmc-rank02.pt"
    mapping = stage.parent / "masquant-group64-20261201/mapping.pt"
    candidates = list((project / "results/w4a8-work/training").rglob("mas_parameters.pth"))
    require(len(candidates) == 1, "Expected a single historical author-code W4A8 smoothing checkpoint")
    scales = candidates[0]
    # Freeze the exact fit manifest used by the historical uniform-rank pilot.
    widths = budget / "fit/widths.json"
    plan_data = control.load_plan(plan)
    for path, target in (
        (scales, SCALE),
        (cmc, CMC),
        (mapping, MAPPING),
        (widths, WIDTHS),
        (cache, control.CACHE_SHA),
    ):
        require(control.digest(path) == target, f"Historical input has changed: {path}")
    prior = control.read(reference / "done.json")
    require(
        prior["method"] == "group64-modal"
        and prior["smoothing_sha256"] == SCALE
        and prior["mapping_sha256"] == MAPPING
        and prior["width_map_sha256"] == WIDTHS
        and prior["rank_ratio"] == RATIO
        and prior["cmc_bf16_bytes"] == NBYTES
        and prior["failures"] == 0
        and prior["scales_per_token"] == 13104
        and Path(prior["cmc"]).resolve() == cmc
        and control.read(reference / "evaluation-plan.json") == plan_data,
        "Historical uniform-rank .05 TextVQA-128 reference differs",
    )
    trace = control.read(widths)["trace_config"]
    require(
        Path(trace["model"]).resolve() == model
        and Path(trace["cache"]).resolve() == cache
        and trace["model_config"] == control.read(model / "config.json"),
        "Wrong dense model or calibration cache",
    )
    shapes = projection_shapes(trace["model_config"])
    require(len(shapes) == 252 and scale_counts(shapes)[64] == 13104, "Wrong VL-3B projection layout")
    return SimpleNamespace(
        budget=budget,
        reference=reference,
        model=model,
        author=author,
        cache=cache,
        plan=plan,
        plan_data=plan_data,
        cmc=cmc,
        mapping=mapping,
        scales=scales,
        shapes=shapes,
    )


def table_sha(table):
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_matrix(name, module, weight, text_scale, vision_scale, quantizer, tensor_record):
    require(
        module.q_weight.dtype == weight.dtype == torch.bfloat16
        and module.q_weight.shape == weight.shape
        and torch.equal(module.text_smooth_scale, text_scale)
        and torch.equal(module.vision_smooth_scale, vision_scale),
        f"Live weight geometry or smoothing differs from the original checkpoint: {name}",
    )
    expected = quantizer((weight.to(torch.bfloat16) * text_scale).to(weight.dtype))
    require(
        expected.dtype == torch.bfloat16
        and torch.equal(expected.view(torch.int16), module.q_weight.view(torch.int16)),
        f"Live W4 weight differs bit-for-bit from the original per-output quantization: {name}",
    )
    return tensor_record(module.q_weight)


@torch.inference_mode()
def audit_weights(modules, files, control):
    from fit_widths import active_scales, load_weight
    from quantize.quantizer import UniformAffineQuantizer

    require(
        Path(inspect.getfile(UniformAffineQuantizer)).resolve()
        == (files.author / "quantize/quantizer.py").resolve(),
        "Weight verification must use the frozen author quantizer",
    )
    index = control.read(files.model / "model.safetensors.index.json")["weight_map"]
    scales = torch.load(files.scales, map_location="cpu", weights_only=True)
    # Use a new author quantizer. Checking the dense reference must not mutate a live weight or quantizer.
    quant = UniformAffineQuantizer(
        n_bits=4,
        per_channel_axes=[0],
        symmetric=True,
        dynamic_method="per_channel",
        group_size=0,
        lwc=False,
        disable_zero_point=False,
    )
    table = {}
    for name, module in modules:
        weight = load_weight(files.model, index, name, module.q_weight.device)
        text, vision = active_scales(scales, name, weight)
        table[name] = verify_matrix(name, module, weight, text, vision, quant, control.tensor_record)
        del weight, text, vision
    require(
        set(table) == set(files.shapes) and len(table) == 252, "Incomplete independent W4 verification"
    )
    return table


def evaluate(stage, project, out, arm, cap):
    require(
        stage in out.parents and not out.exists() and cap > 0,
        "Use a fresh output subdirectory and a positive cap",
    )
    control, base, runtime = dependencies(stage)
    files = sources(stage, project, control)
    original_configure, original_write = base.configure, base.write_json
    live = {}

    def configure(model, selected, entries, expected, geometry, **options):
        from quantize.int_linear import QuantLinear

        require(
            not live
            and geometry == files.shapes
            and expected == 13104
            and selected == dict.fromkeys(geometry, 64)
            and options == {"separate_orders": True},
            "A single modal group64 configuration is required",
        )
        require(
            Path(inspect.getfile(QuantLinear)).resolve()
            == (files.author / "quantize/int_linear.py").resolve()
            and not hasattr(sys.modules[QuantLinear.__module__], "quantize_activation"),
            "The training overlay leaked into evaluation",
        )
        mods = [
            (name, module) for name, module in model.named_modules() if isinstance(module, QuantLinear)
        ]
        live.update(control.audit_modules(mods, geometry, RATIO))
        require(
            all(
                "forward" not in vars(m.act_quantizer) and not m.act_quantizer._forward_pre_hooks
                for _, m in mods
            ),
            "Activation quantizer was already configured",
        )
        mods = original_configure(model, selected, entries, expected, geometry, **options)
        before = audit_weights(mods, files, control)
        ref = runtime.install(
            mods, files.model, files.author, arm, out, entries, configure_cpu=original_configure
        )
        require(
            ref["projection_count"] == 252
            and ref["compensated_projection_count"] == 216
            and ref["retained_bf16_bytes"] == NBYTES,
            "Installed runtime uses the wrong CMC budget or coverage",
        )
        for name, module in mods:
            require(
                control.tensor_record(module.q_weight) == before[name],
                f"Installing {arm} changed main W4 weight: {name}",
            )
        live["main_weight_sha256"] = table_sha(before)
        control.write_new(
            out / "main-weight-audit.json",
            {
                "verified": True,
                "projections": before,
                "independently_recomputed": 252,
                "bitwise_equal_after_runtime_install": 252,
                "main_weight_sha256": live["main_weight_sha256"],
                "scope": "BF16 storage of the simulated main W4 matrices; SHA includes shape and dtype.",
            },
        )
        live["runtime"] = ref
        return mods

    def write(path, record):
        if path.name in ("budget-run.json", "done.json"):
            require(
                record["method"] == "group64-modal"
                and record["rank_ratio"] == RATIO
                and record["cmc_bf16_bytes"] == live["cmc_bf16_bytes"] == NBYTES
                and record["scales_per_token"] == 13104
                and record["smoothing_sha256"] == SCALE
                and record["mapping_sha256"] == MAPPING
                and record["width_map_sha256"] == WIDTHS
                and record["dtype"] == "torch.bfloat16"
                and record["max_new_tokens"] == 128
                and record["eos_bias"] == 0
                and record["fast_decode"]["passed"] is True
                and not record["fast_decode"]["mismatches"]
                and all(record["smoke"][m]["projections"] == 252 for m in ("image_text", "text_only")),
                "Unexpected runtime or failed formal generation preflight",
            )
            record = {
                **record,
                **live,
                "arm": arm,
                "cmc_mother_sha256": CMC,
                "cmc_mother_rank_ratio": 0.2,
                "cmc_rank_strategy": "uniform",
                "main_weight_audit_sha256": control.digest(out / "main-weight-audit.json"),
                "plan_sha256": control.PLAN_SHA,
                "fit_width": 64,
                "original_smoothing_activation_bits": 8,
                "original_smoothing_vision_loss_coefficient": 0.5,
                "feedback_runtime_sha256": control.digest(Path(runtime.__file__)),
                "evaluation_wrapper_sha256": control.digest(Path(__file__).resolve()),
                "generic_evaluation_sha256": control.digest(Path(base.__file__)),
                "original_textvqa128_reference": str(files.reference),
            }
        original_write(path, record)
        if path.name == "budget-run.json":
            import textvqa_by_manifest as formal

            evaluate_model = formal.evaluate_model

            def traced(model_path, model, output, limit):
                require(model_path == files.model and output == out, "Unexpected formal dataset target")
                return control.trace_formal_inputs(
                    evaluate_model,
                    formal.adapter.LMMClass,
                    model_path,
                    model,
                    output,
                    limit,
                    files.plan_data,
                )

            hooks.enter_context(patch.object(formal, "evaluate_model", traced))

    def isolated(source):
        require(Path(source).resolve() == files.author, "Unexpected working directory")
        os.chdir(out)

    cmd = [
        "eval_budget.py",
        "--root",
        str(project),
        "--work",
        str(files.budget),
        "--fit-dir",
        "fit",
        "--method",
        "group64-modal",
        "--rank",
        str(RATIO),
        "--scales",
        str(files.scales),
        "--cmc",
        str(files.cmc),
        "--mapping",
        str(files.mapping),
        "--dataset",
        "textvqa",
        "--plan",
        str(files.plan),
        "--output",
        str(out),
        "--gpu-cap-mib",
        str(cap),
        "--fast-decode",
        "--verify",
    ]
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(base, "configure", configure))
        hooks.enter_context(patch.object(base, "write_json", write))
        hooks.enter_context(
            patch.object(base, "os", SimpleNamespace(environ=os.environ, chdir=isolated))
        )
        hooks.enter_context(patch.object(sys, "argv", cmd))
        base.main()
    result = control.read(out / "done.json")
    summary = control.check_results(out, files.plan)
    require(
        result["failures"] == 0
        and control.read(out / "summary.json")["execution"]["model"] == str(files.model),
        "Unexpected model or failed official questions",
    )
    control.write_new(
        out / "feedback-eval-done.json",
        {
            **result,
            **summary,
            "verified": True,
            "input_tensor_trace_sha256": control.digest(out / "input_tensor_trace.jsonl"),
            "evaluation_token_trace_sha256": control.digest(out / "token_trace.jsonl"),
            "per_question_scores_sha256": control.digest(out / "per_question_scores.jsonl"),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=STAGE)
    p.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu-cap-mib", type=int, required=True)
    p.add_argument("--arm", choices=("original", "feedback"), required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    require(torch.cuda.device_count() == 1, "Expose only the leased GPU")
    evaluate(a.stage.resolve(), a.root.resolve(), a.output.resolve(), a.arm, a.gpu_cap_mib)


if __name__ == "__main__":
    main()
