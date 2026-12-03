"""Evaluate the newly trained contiguous-64 A4 MAS checkpoint on frozen TextVQA-128."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch


STAGE = Path("/homeB/wujiaheng/masquant-train-group64-20261203")
MODEL = "Qwen2.5-VL-3B-Instruct"
PLAN_SHA = "acdf31416f8793f27d305423e211731d96bb9c0daabb645f2b76f7f0f38e717a"
CACHE_SHA = "ae7db6a9abae5b97d0150cf1dd28ed157ce39d6a3a7bfcdb36845188c084c48e"
BUDGET = {0.05: 262545408, 0.2: 1027104768}
TASK = "textvqa_val"
TENSOR_KEYS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_new(path, record):
    with path.open("x", encoding="utf8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_record(value):
    # Match SplitQ tensor_digest: dtype/shape header followed by contiguous raw bytes.
    tensor = value.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(tensor.shape), str(tensor.dtype))).encode())
    h.update(tensor.view(torch.uint8).numpy().tobytes())
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape), "sha256": h.hexdigest()}


def trace_formal_inputs(evaluator, adapter_class, model_path, model, output, limit, plan):
    """Observe only the author's formal one-request calls, at the final model.generate boundary."""
    require(limit == len(plan["original_doc_ids"]) == 128, "Expected the frozen 128 questions")
    original_until = adapter_class.generate_until
    original_generate = model.generate
    seen = set()
    current = None

    def one_request(adapter, requests):
        nonlocal current
        require(len(requests) == 1 and current is None, "Expected one active formal request")
        _, _, _, local, task, split = requests[0].args
        local = int(local)
        require(0 <= local < limit and local not in seen and (task, split) == (TASK, "validation")
                and adapter.model is model, "Unexpected formal request or model")
        current = local
        try:
            result = original_until(adapter, requests)
            require(local in seen, "Formal request did not call generate")
            return result
        finally:
            current = None

    def generate(*args, **kwargs):
        require(current is not None and current not in seen and not args,
                "Expected one named-input generation per formal request")
        inputs = {k: tensor_record(kwargs[k]) for k in TENSOR_KEYS}
        row = {"doc_id": current, "original_doc_id": plan["original_doc_ids"][current],
               "question_id": plan["question_ids"][current], "inputs": inputs}
        stream.write(json.dumps(row) + "\n")
        stream.flush()
        seen.add(current)
        return original_generate(*args, **kwargs)

    with (output / "input_tensor_trace.jsonl").open("x", encoding="utf-8") as stream:
        with patch.object(model, "generate", generate), patch.object(adapter_class, "generate_until", one_request):
            result = evaluator(model_path, model, output, limit)
    require(seen == set(range(limit)), "Incomplete formal tensor trace")
    return result


def deps(stage):
    for folder in ("masquant-equal-a4-20261203", "masquant-budget-20261202"):
        if (stage.parent / folder).is_dir():
            sys.path.append(str(stage.parent / folder))
    modules = ("eval_budget", "fit_widths", "cmc_rank_replay", "qwen_vl_layout")
    files = {}
    for name in modules:
        spec = importlib.util.find_spec(name)
        require(spec is not None and spec.origin, f"Missing evaluation dependency: {name}")
        source = Path(spec.origin).resolve()
        files[name] = {"path": str(source), "sha256": digest(source)}
    return files


def verified_artifacts(stage, project):
    from build_train_contiguous64_cmc import source_hashes, verify_training

    full = verify_training(stage, project)
    marker_path = stage / "contiguous64-cmc-done.json"
    info = read(marker_path)
    require(
        full["verified"] is True
        and info["verified"] is True
        and info["mother_rank_ratio"] == 0.2
        and info["quant_cmc"] == 0
        and info["visual_cmc_count"] == 216
        and info["projection_count"] == 252
        and info["training_done_sha256"] == digest(stage / "full-done.json")
        and info["author_source_sha256"]
        == source_hashes(project / "author/masquant", read(stage / "training-registered.json")),
        "A verified full training run and its rank-0.2 CMC mother bank are required",
    )
    paths = {}
    for name in ("scales", "white", "cmc"):
        path = Path(info[name])
        require(path.is_absolute(), f"Expected absolute {name} path")
        path = path.resolve(strict=True)
        require(stage in path.parents and path.is_file(), f"{name} must come from this stage")
        require(digest(path) == info[name + "_sha256"], f"Fresh {name} hash mismatch")
        paths[name] = path
    require(
        len(set(paths.values())) == 3
        and paths["scales"] == Path(full["checkpoint"]).resolve()
        and paths["cmc"].parent.parent == stage / "cmc-attempts"
        and paths["cmc"].parent == paths["white"].parent
        and read(paths["cmc"].parent / "verified.json") == info
        and info["scales_sha256"] == full["checkpoint_sha256"]
        and info["training_registration_sha256"] == full["registration_sha256"],
        "CMC inputs are disconnected from the verified trained scales",
    )
    return {**info, "cmc_manifest_sha256": digest(marker_path)}, paths


def load_plan(path):
    require(digest(path) == PLAN_SHA, "Expected the original image-disjoint TextVQA-128 manifest")
    plan = read(path)
    ids = plan["original_doc_ids"]
    require(ids == sorted(set(ids)) and ids[0] >= 0 and ids[-1] < 5000, "Invalid original row IDs")
    require(
        all(
            len(plan[k]) == len(set(plan[k])) == 128
            for k in ("original_doc_ids", "question_ids", "image_ids")
        ),
        "Plan must cover 128 distinct rows, questions and images",
    )
    return plan


def identity_entries(shapes):
    mappings = {}
    for name, (_, inputs) in shapes.items():
        order = torch.arange(inputs, dtype=torch.int64)
        mappings[name] = {"text": order, "image": order}
    return mappings


def check_identity(entries, shapes):
    require(set(entries) == set(shapes), "Identity mappings omit or add a projection")
    for name, (_, inputs) in shapes.items():
        expected = torch.arange(inputs, dtype=torch.int64)
        pair = entries[name]
        require(set(pair) == {"text", "image"}, f"Wrong mapping modalities: {name}")
        for order in pair.values():
            require(
                order.dtype == expected.dtype and torch.equal(order, expected), f"Non-identity: {name}"
            )


def prepare(stage, project):
    source_files = deps(stage)
    from qwen_vl_layout import projection_shapes, scale_counts

    info, paths = verified_artifacts(stage, project)
    plan_path = stage.parent / "masquant-replication128-20261201/plan.json"
    load_plan(plan_path)
    cache = project / f"author/masquant/cache/dataloader_{MODEL}_text-vision_128.cache"
    require(digest(cache) == CACHE_SHA, "Wrong calibration cache for the generation verification")
    model = project / "models" / MODEL
    config_path = model / "config.json"
    config = read(config_path)
    shapes = projection_shapes(config)
    require(len(shapes) == 252 and scale_counts(shapes)[64] == 13104, "Unexpected 3B geometry")
    shared = {
        "scale_sha256": info["scales_sha256"],
        "cmc": str(paths["cmc"]),
        "cmc_sha256": info["cmc_sha256"],
        "white_sha256": info["white_sha256"],
        "training_registration_sha256": info["training_registration_sha256"],
        "cmc_manifest_sha256": info["cmc_manifest_sha256"],
        "plan_sha256": PLAN_SHA,
        "width": 64,
        "ordering": "identity",
        "samples_used_to_fit_order": 0,
    }
    fit = {
        **shared,
        "trace_config": {"model": str(model), "model_config": config, "cache": str(cache)},
        "generation_verification_cache_sha256": CACHE_SHA,
        "model_config_sha256": digest(config_path),
        "evaluator_dependencies": source_files,
        "scale_budget": 13104,
        "methods": {},
        "scope": "3B trained W4A4 MAS, contiguous activation groups of 64 in training and inference",
    }
    directory = stage / "fit"
    mapping_path = directory / "identity.pt"
    width_path = directory / "widths.json"
    if not directory.exists():
        with TemporaryDirectory(dir=stage) as temp:
            folder = Path(temp) / "fit"
            folder.mkdir()
            torch.save(
                {"metadata": shared, "mappings": identity_entries(shapes)}, folder / "identity.pt"
            )
            write_new(folder / "widths.json", {**fit, "mapping_sha256": digest(folder / "identity.pt")})
            try:
                folder.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    expected_fit = {**fit, "mapping_sha256": digest(mapping_path)}
    require(read(width_path) == expected_fit, "Existing width assets differ from this experiment")
    loaded = torch.load(mapping_path, weights_only=True, map_location="cpu")
    require(loaded["metadata"] == shared, "Existing identity mapping provenance changed")
    check_identity(loaded["mappings"], shapes)
    return paths, plan_path, expected_fit, shapes


def audit_modules(modules, shapes, ratio):
    names = [name for name, _ in modules]
    require(len(names) == len(set(names)) == 252 and set(names) == set(shapes), "Coverage != 252")
    compensated, total_bytes, scales = 0, 0, 0
    for name, module in modules:
        out, ins = shapes[name]
        aq, wq = module.act_quantizer, module.weight_quantizer
        require(
            (module.out_features, module.in_features) == (out, ins)
            and tuple(module.q_weight.shape) == (out, ins)
            and module.q_weight.dtype == torch.bfloat16
            and aq.enable
            and aq.symmetric
            and aq.n_bits == 4
            and aq.dynamic_method == "per_token"
            and not aq.group_size
            and wq.enable
            and wq.symmetric
            and wq.n_bits == 4
            and wq.dynamic_method == "per_channel"
            and not wq.group_size
            and not wq.lwc
            and module.La is None
            and module.Ra is None,
            f"Wrong W4A4 quantizer, projection shape or audio compensation: {name}",
        )
        require(ins % 64 == 0, f"Channels not divisible by 64: {name}")
        scales += ins // 64
        if name.endswith(".down_proj"):
            require(module.Lv is module.Rv is None, f"Unexpected down-projection compensation: {name}")
            continue
        left, right = module.Lv, module.Rv
        rank = max(32, int(min(ins, out) * ratio))
        require(
            left is not None
            and right is not None
            and left.shape == (ins, rank)
            and right.shape == (rank, out)
            and left.dtype == right.dtype == torch.bfloat16,
            f"Invalid runtime CMC factors: {name}",
        )
        compensated += 1
        total_bytes += (left.numel() + right.numel()) * left.element_size()
    require((compensated, total_bytes, scales) == (216, BUDGET[ratio], 13104), "Runtime budget mismatch")
    return {
        "decoder_quantized_linear_layers": 252,
        "cmc_projections": compensated,
        "cmc_bf16_bytes": total_bytes,
        "scales_per_token": scales,
    }


def check_results(out, plan_path):
    plan = load_plan(plan_path)
    require(digest(out / "evaluation-plan.json") == PLAN_SHA, "Output has the wrong question plan")
    holdout = read(out / "holdout_manifest.json")
    require(all(holdout[k] == plan[k] for k in ("original_doc_ids", "question_ids")), "Holdout mismatch")
    require(not (out / "failures.jsonl").read_text(encoding="utf8").strip(), "Evaluation has failures")
    samples = read(out / "samples.json")[TASK]
    rows = {"samples": samples}
    for key in ("predictions", "token_trace", "per_question_scores", "input_tensor_trace"):
        with (out / (key + ".jsonl")).open(encoding="utf8") as stream:
            rows[key] = [json.loads(line) for line in stream]
    for key, values in rows.items():
        require(
            [x["doc_id"] for x in values] == list(range(128)), f"Wrong {key} question order or count"
        )
    scores = []
    for i, sample in enumerate(samples):
        pred, trace, row = (
            rows[key][i] for key in ("predictions", "token_trace", "per_question_scores")
        )
        question_id = plan["question_ids"][i]
        tensor_row = rows["input_tensor_trace"][i]
        tensors = tensor_row["inputs"]
        require(tensor_row["original_doc_id"] == row["original_doc_id"] and tensor_row["question_id"] == question_id
                and set(tensors) == set(TENSOR_KEYS) and all(t["shape"] and t["dtype"].startswith("torch.")
                and len(bytes.fromhex(t["sha256"])) == 32 for t in tensors.values()),
                f"Formal input tensor audit mismatch at row {i}")
        ids_dtype = {"torch.int64": torch.int64, "torch.int32": torch.int32}[tensors["input_ids"]["dtype"]]
        require(tensors["input_ids"] == tensor_record(torch.tensor([trace["input_ids"]], dtype=ids_dtype)),
                f"Input digest differs from independent author token trace at row {i}")
        require(
            row["original_doc_id"] == plan["original_doc_ids"][i]
            and question_id == row["question_id"] == sample["doc"]["question_id"]
            and sample["doc"]["flickr_original_url"] == plan["image_ids"][i],
            f"Question or image mismatch at row {i}",
        )
        require(
            pred["failure"] is None
            and sample["filtered_resps"] == [pred["prediction"]]
            and sample["resps"] == [[pred["prediction"]]]
            and sample["exact_match"] == row["score"]
            and 0 <= row["score"] <= 1,
            f"Prediction and official per-question score disagree at row {i}",
        )
        prompt, gen, local, task, split = sample["arguments"]
        require(
            prompt.endswith("\nAnswer the question using a single word or phrase.")
            and (local, task, split) == (i, TASK, "validation")
            and gen == {"max_new_tokens": 128, "temperature": 0, "top_p": None, "num_beams": 1}
            and trace["use_cache"] is True
            and trace["eos_bias"] == 0
            and trace["effective_eos_id"] == 151645
            and len(trace["input_ids"]) > 0
            and 0 < len(trace["output_ids"]) <= 128,
            f"Wrong generation protocol at row {i}",
        )
        scores.append(row["score"])
    summary = read(out / "summary.json")
    execution = summary["execution"]
    official = summary["results"][TASK]["exact_match,none"]
    require(
        execution["dtype"] == "torch.bfloat16"
        and execution["attention"] == "flash_attention_2"
        and execution["dataset_revision"] == "9c0699cd19768ac5ab97568f6b3cbac4c0062884"
        and math.isclose(official, math.fsum(scores) / 128, rel_tol=0, abs_tol=1e-10),
        "Official score, model precision, attention or data revision differs",
    )
    return {"questions": 128, "official_exact_match": official, "official_score_percent": 100 * official}


def evaluate(stage, project, ratio, out, gpu_cap):
    require(
        stage in out.parents and not out.exists(), "Evaluation requires a fresh directory in this stage"
    )
    require(gpu_cap > 0, "Supply a positive GPU cap")
    sys.dont_write_bytecode = True
    paths, plan_path, fit, shapes = prepare(stage, project)
    import eval_budget as base

    original_configure, original_write = base.configure, base.write_json
    live = {}
    width_hash = digest(stage / "fit/widths.json")

    def configure(model, selected, mappings, expected, geometry, **options):
        import main as author
        import quantize.int_linear as int_linear

        original = (project / "author/masquant").resolve()
        require(
            Path(author.__file__).resolve() == original / "main.py"
            and Path(int_linear.__file__).resolve() == original / "quantize/int_linear.py"
            and not hasattr(int_linear, "quantize_activation"),
            "Training overlay leaked into inference",
        )
        require(
            not live
            and geometry == shapes
            and expected == 13104
            and selected == dict.fromkeys(shapes, 64)
            and not any(options.values()),
            "Only one contiguous64 configure pass is allowed",
        )
        check_identity(mappings, shapes)
        before = [(n, m) for n, m in model.named_modules() if isinstance(m, int_linear.QuantLinear)]
        live.update(audit_modules(before, shapes, ratio))
        for name, module in before:
            require(
                "forward" not in vars(module.act_quantizer)
                and not module.act_quantizer._forward_pre_hooks,
                f"Activation quantizer already wrapped at {name}",
            )
        modules = original_configure(model, selected, mappings, expected, geometry, **options)
        require(
            len(modules) == len(before)
            and all(
                n == bn and m is bm and "forward" in vars(m.act_quantizer)
                for (n, m), (bn, bm) in zip(modules, before)
            ),
            "Grouped quantizer installation is incomplete",
        )
        return modules

    def write(path, record):
        if path.name in ("budget-run.json", "done.json"):
            require(
                all(record[k] == live[k] for k in ("cmc_bf16_bytes", "scales_per_token"))
                and record["cmc"] == str(paths["cmc"])
                and record["mapping_sha256"] == fit["mapping_sha256"]
                and record["smoothing_sha256"] == fit["scale_sha256"]
                and record["width_map_sha256"] == width_hash
                and record["rank_ratio"] == ratio
                and record["max_new_tokens"] == 128
                and record["eos_bias"] == 0
                and record["dtype"] == "torch.bfloat16"
                and record["mode"] == "W4A4 simulated"
                and record["fast_decode"]["passed"] is True
                and not record["fast_decode"]["mismatches"]
                and all(record["smoke"][k]["projections"] == 252 for k in ("image_text", "text_only")),
                "Generic evaluation metadata or generation checks differ from this arm",
            )
            record = {
                **record,
                **live,
                "method": "MASQuant",
                "variant": "A4-trained contiguous64",
                "fit": "fixed width 64, identity in both modalities",
                "training_weight_bits": 4,
                "training_activation_bits": 4,
                "activation_group_width": 64,
                "activation_order": "identity",
                "cmc_rank_strategy": "uniform",
                "cmc_mother_rank_ratio": 0.2,
                "cmc_sha256": fit["cmc_sha256"],
                "cmc_manifest_sha256": fit["cmc_manifest_sha256"],
                "white_sha256": fit["white_sha256"],
                "training_registration_sha256": fit["training_registration_sha256"],
                "plan_sha256": PLAN_SHA,
                "eval_wrapper_sha256": digest(Path(__file__).resolve()),
            }
        original_write(path, record)
        if path.name == "budget-run.json":
            # The smoke and fast-decode equivalence runs are already complete here.
            import textvqa_by_manifest as formal

            original = formal.evaluate_model
            plan = load_plan(plan_path)

            def with_inputs(model_path, model, output, limit):
                require(output == out, "Unexpected formal evaluation directory")
                return trace_formal_inputs(original, formal.adapter.LMMClass, model_path, model, output, limit, plan)

            hooks.enter_context(patch.object(formal, "evaluate_model", with_inputs))

    cmd = [
        "eval_budget.py",
        "--root",
        str(project),
        "--work",
        str(stage),
        "--fit-dir",
        "fit",
        "--method",
        "group64-text",
        "--scales",
        str(paths["scales"]),
        "--cmc",
        str(paths["cmc"]),
        "--mapping",
        str(stage / "fit/identity.pt"),
        "--dataset",
        "textvqa",
        "--plan",
        str(plan_path),
        "--output",
        str(out),
        "--rank",
        str(ratio),
        "--verify",
        "--fast-decode",
        "--gpu-cap-mib",
        str(gpu_cap),
    ]
    def author_workdir(source):
        require(Path(source).resolve() == (project / "author/masquant").resolve(), "Unexpected evaluator entry path")
        # infer_mas.py creates two relative output directories even with explicit CMC inputs.
        # eval_budget already created a fresh out; keep those directories there.
        os.chdir(out)

    with (
        ExitStack() as hooks,
        patch.object(base, "configure", configure),
        patch.object(base, "write_json", write),
        patch.object(base, "os", SimpleNamespace(environ=os.environ, chdir=author_workdir)),
        patch.object(sys, "argv", cmd),
    ):
        base.main()
    record = read(out / "done.json")
    require(
        record["failures"] == 0 and record["cmc_bf16_bytes"] == BUDGET[ratio], "Incomplete generic run"
    )
    summary = check_results(out, plan_path)
    require(
        read(out / "summary.json")["execution"]["model"] == fit["trace_config"]["model"], "Wrong model"
    )
    write_new(
        out / "contiguous64-eval-done.json",
        {
            "verified": True,
            **record,
            **summary,
            "gpu_cap_mib": gpu_cap,
            "per_question_scores_sha256": digest(out / "per_question_scores.jsonl"),
            "evaluation_token_trace_sha256": digest(out / "token_trace.jsonl"),
            "input_tensor_trace_sha256": digest(out / "input_tensor_trace.jsonl"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    run = sub.add_parser("eval")
    for target in (prep, run):
        target.add_argument("--stage", type=Path, default=STAGE)
        target.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    run.add_argument("--rank", type=float, choices=tuple(BUDGET), required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--gpu-cap-mib", type=int, required=True)
    args = parser.parse_args()
    stage, project = args.stage.resolve(), args.root.resolve()
    if args.command == "prepare":
        prepare(stage, project)
        print(stage / "fit/widths.json")
    else:
        evaluate(stage, project, args.rank, args.output.resolve(), args.gpu_cap_mib)


if __name__ == "__main__":
    main()
