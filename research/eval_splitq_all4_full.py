"""Evaluate one official SplitQ partition after lowering its frozen isolated branch to W4A4."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time


SOURCE = Path("/homeB/wujiaheng/masquant-splitq-stage-20261202")
BRIDGE = Path("/homeB/wujiaheng/masquant-splitq-bridge128-20261203")
PROJECT = Path.home() / "masquant-repro"
PARTS = ("textvqa-0", "textvqa-1", "textvqa-2", "textvqa-3", "textvqa-long", "ocrbench")
INPUTS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
GENERATION = (
    "eos_token_id",
    "pad_token_id",
    "do_sample",
    "temperature",
    "top_p",
    "num_beams",
    "max_new_tokens",
    "use_cache",
)
FACTORS = ("L1_cws", "L2_cws", "L1_mac", "L2_mac")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def append(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
    stream.flush()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def native_partition(part):
    spec = importlib.util.spec_from_file_location("native_partition", SOURCE / "splitq_parallel_eval.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    ids = native.PARTS[part]
    text = sorted(i for tag, rows in native.PARTS.items() if tag != "ocrbench" for i in rows)
    if text != list(range(5000)) or sorted(native.LONG_TEXTVQA) != [787, 1681, 2145, 2157, 2158]:
        raise ValueError("Unexpected native TextVQA partition or large-image IDs")
    if native.PARTS["ocrbench"] is not None:
        raise ValueError("OCRBench must retain the native full test split")
    native.install_partition(ids)
    return ("ocrbench", list(range(1000))) if ids is None else ("textvqa_val", list(ids))


def install_fusion_audit():
    from splitq import checkpoint
    from splitq.quantization.linear import SplitQLinear
    from splitq_isolation_intervention import install, tensor_digest

    records = install(4, 4)
    original_bake = checkpoint.bake_layer
    original_fuse = SplitQLinear.reparameterize
    layer_index = 0

    def bake(layer, *args, **kwargs):
        nonlocal layer_index
        projections = {
            name: module for name, module in layer.named_modules() if isinstance(module, SplitQLinear)
        }
        if set(projections) != {
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        }:
            raise ValueError(
                f"Unexpected SplitQ projection paths at layer {layer_index}: {list(projections)}"
            )
        for name, module in projections.items():
            module._all4_audit_name = f"layers.{layer_index}.{name}"
        if getattr(layer.self_attn, "layer_idx", layer_index) != layer_index:
            raise ValueError("Checkpoint decoder order differs from the saved layer index")
        layer_index += 1
        return original_bake(layer, *args, **kwargs)

    def watch_factors(method_name, branch):
        original = getattr(SplitQLinear, method_name)

        def build(module, *args, **kwargs):
            factors = original(module, *args, **kwargs)
            if hasattr(module, "_all4_pre_factors"):
                for index, value in enumerate(factors, 1):
                    module._all4_pre_factors[f"L{index}_{branch}"] = tensor_digest(value)
            return factors

        setattr(SplitQLinear, method_name, build)

    def fuse(module, *args, **kwargs):
        module._all4_pre_factors = {}
        settings = module.args
        if not (
            module.is_cws
            and module.is_mac
            and settings.cws_w_bits
            == settings.cws_a_bits
            == settings.mac_w_bits
            == settings.mac_a_bits
            == 16
        ):
            raise ValueError(f"Expected the unchanged floating CWS/MAC at {module._all4_audit_name}")
        result = original_fuse(module, *args, **kwargs)
        before = module._all4_pre_factors
        if set(before) != set(FACTORS):
            raise ValueError(f"Missing CWS or MAC before fusion at {module._all4_audit_name}")
        records[-1].update(projection_path=module._all4_audit_name, pre_fusion_cws_mac_sha256=before)
        del module._all4_pre_factors
        return result

    watch_factors("_build_cws_weight", "cws")
    watch_factors("_build_mac_weight", "mac")
    checkpoint.bake_layer = bake
    SplitQLinear.reparameterize = fuse
    return records


def verify_fusion(records, reference):
    if (
        len(records) != 252
        or len(reference) != 252
        or len({r["projection_path"] for r in records}) != 252
    ):
        raise ValueError("Expected all 252 named projections of the 36-layer model")
    for current, old in zip(records, reference):
        for key, value in old.items():
            if current[key] != value:
                raise ValueError(
                    f"Independent 4/4 endpoint mismatch at {current['projection_path']} field {key}"
                )
    return fingerprint(records)


def runtime_weight_audit(model, records):
    from splitq_isolation_intervention import tensor_digest

    def describe(value):
        if value is None:
            return None
        return {"dtype": str(value.dtype), "shape": list(value.shape), "sha256": tensor_digest(value)}

    rows = []
    modules = {m._all4_audit_name: m for m in model.modules() if hasattr(m, "_all4_audit_name")}
    if len(modules) != 252:
        raise ValueError("Expected all 252 SplitQ modules on the first real forward")
    for record in records:
        name = record["projection_path"]
        module = modules[name]
        tensors = {"main": module.linear.weight, "isolated": module.isolated_weight}
        tensors.update({key: getattr(module, key) for key in FACTORS})
        rows.append(
            {"projection_path": name, "tensors": {key: describe(v) for key, v in tensors.items()}}
        )
    return {
        "population": "Effective stored weights after the first real generation, including native forward casts",
        "sha256": fingerprint(rows),
        "projections": rows,
    }


def install_tracing(output, task, ids, records, reference):
    import torch
    from splitq.evaluation import qwen
    from splitq_isolation_intervention import tensor_digest

    original = qwen.SplitQQwenEval.generate_until
    original_progress = qwen.tqdm

    def quiet_progress(*args, **kwargs):
        kwargs["disable"] = True
        return original_progress(*args, **kwargs)

    qwen.tqdm = quiet_progress

    def logged(adapter, requests):
        write(
            output / "fusion-audit.json", {"fusion_sha256": fingerprint(records), "projections": records}
        )
        verify_fusion(records, reference)
        model = adapter.model
        model_generate = model.generate
        current = {}

        def generate(*args, **kwargs):
            if (
                args
                or kwargs["do_sample"]
                or kwargs["max_new_tokens"] != 128
                or kwargs["num_beams"] != 1
            ):
                raise ValueError("Unexpected native generation arguments")
            current["generation"] = {k: kwargs[k] for k in GENERATION}
            current["inputs"] = {
                k: {
                    "shape": list(kwargs[k].shape),
                    "dtype": str(kwargs[k].dtype),
                    "sha256": tensor_digest(kwargs[k]),
                }
                for k in INPUTS
            }
            generated = model_generate(**kwargs)
            current["output_ids"] = generated[0, kwargs["input_ids"].shape[-1] :].detach().cpu().tolist()
            return generated

        def finite(_module, _args, logits):
            if not torch.isfinite(logits[:, -1]).all():
                raise FloatingPointError("Nonfinite SplitQ last-token logits")

        result, seen = [], set()
        handle = model.lm_head.register_forward_hook(finite)
        model.generate = generate
        try:
            with (
                (output / "predictions.jsonl").open("x", encoding="utf-8") as pred,
                (output / "token_trace.jsonl").open("x", encoding="utf-8") as trace,
                (output / "failures.jsonl").open("x", encoding="utf-8") as failed,
            ):
                for request in requests:
                    prompt, _, _, index, req_task, _ = request.args
                    if req_task != task or not 0 <= index < len(ids) or index in seen:
                        raise ValueError(f"Unexpected request {req_task}, local index {index}")
                    seen.add(index)
                    identity = {"doc_id": index, "original_doc_id": ids[index]}
                    current.clear()
                    current.update(identity, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
                    try:
                        (answer,) = original(adapter, [request])
                        if "output_ids" not in current:
                            raise ValueError("No model.generate trace for this response")
                        if not result:
                            write(
                                output / "runtime-weight-audit.json",
                                runtime_weight_audit(model, records),
                            )
                    except Exception as exc:
                        append(failed, {**current, "failure": type(exc).__name__, "message": str(exc)})
                        raise
                    append(trace, current)
                    append(pred, {**identity, "prediction": answer})
                    result.append(answer)
                    if len(result) % 50 == 0:
                        print(f"{task} completed {len(result)}/{len(ids)}", flush=True)
        finally:
            model.generate = model_generate
            handle.remove()
        if seen != set(range(len(ids))):
            raise ValueError(f"Task returned {len(seen)} of {len(ids)} planned requests")
        return result

    qwen.SplitQQwenEval.generate_until = logged


def official_rows(output, task, ids):
    samples = sorted(read(output / f"samples_{task}.json"), key=lambda r: r["doc_id"])
    scored, predictions = [], {}
    with (output / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            pred = json.loads(line)
            index = pred["doc_id"]
            if index in predictions or pred["original_doc_id"] != ids[index]:
                raise ValueError("Duplicate or incorrectly mapped raw prediction")
            predictions[index] = pred["prediction"]
    if [r["doc_id"] for r in samples] != list(range(len(ids))) or len(samples) != len(predictions):
        raise ValueError("Incomplete official samples")
    for i, row in enumerate(samples):
        if row["filtered_resps"] != [predictions[i]] or row["resps"] != [row["filtered_resps"]]:
            raise ValueError(f"Official scorer and raw generation disagree for {task} row {ids[i]}")
        item = {"doc_id": i, "original_doc_id": ids[i]}
        if task == "textvqa_val":
            item.update(score=row["exact_match"], question_id=row["doc"]["question_id"])
        else:
            item.update(
                score=row["ocrbench_accuracy"]["score"], question_type=row["doc"]["question_type"]
            )
        scored.append(item)
    key = "exact_match,none" if task == "textvqa_val" else "ocrbench_accuracy,none"
    metric = read(output / "metrics.json")["results"][task][key]
    if not math.isclose(sum(r["score"] for r in scored) / len(scored), metric, abs_tol=1e-9):
        raise ValueError("Official aggregate and per-question scores disagree")
    with (output / "per_question_scores.jsonl").open("x", encoding="utf-8") as stream:
        for item in scored:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return metric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, choices=PARTS)
    parser.add_argument("--cap-mib", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.cap_mib <= 0:
        parser.error("A fresh attempt path and a positive GPU memory cap are required")
    import torch
    from splitq import evaluate

    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    try:
        checkpoint = SOURCE / "author-default-w4a4"
        expected_hash = read(BRIDGE / "registered.json")["source_checkpoint_sha256"]
        if read(checkpoint / "manifest.json")["checkpoint"]["sha256"] != expected_hash:
            raise ValueError("Checkpoint differs from the independently verified 128-image endpoint")
        reference = read(BRIDGE / "isolated-w4a4/fusion-audit.json")["projections"]
        torch.set_num_threads(4)
        device = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.cap_mib * 2**20 / device.total_memory))
        task, ids = native_partition(args.part)
        projections = install_fusion_audit()
        install_tracing(args.output, task, ids, projections, reference)
        sys.argv = [
            "splitq.evaluate",
            "--checkpoint",
            str(checkpoint),
            "--model-path",
            str(PROJECT / "models/Qwen2.5-VL-3B-Instruct"),
            "--tasks",
            task,
            "--cache-root",
            str(SOURCE / "task-snapshots"),
            "--output-dir",
            str(args.output),
        ]
        evaluate.main()
        run = read(args.output / "run.json")
        if (
            run["checkpoint_sha256"] != expected_hash
            or run["tasks"] != [task]
            or run["limit"] is not None
        ):
            raise ValueError(
                "Official evaluator provenance differs from the registered checkpoint or task"
            )
        if (args.output / "failures.jsonl").stat().st_size:
            raise ValueError("Partition contains failed requests")
        accuracy = official_rows(args.output, task, ids)
        write(
            args.output / "partition.json",
            {
                "task": task,
                "part": args.part,
                "original_doc_ids": ids,
                "count": len(ids),
                "failures": 0,
                "official_metric_fraction": accuracy,
                "checkpoint_sha256": expected_hash,
                "fusion_sha256": verify_fusion(projections, reference),
                "main_WA_bits": [4, 4],
                "isolated_WA_bits": [4, 4],
                "runtime_weights_sha256": read(args.output / "runtime-weight-audit.json")["sha256"],
                "floating_auxiliaries": "Original CWS and MAC with 16-bit quantizer bypass",
                "logical_decoder_weight_bits": 4
                * sum(r["main_parameters"] + r["isolated_parameters"] for r in projections),
                "seconds_including_load_and_fusion": time.perf_counter() - start,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "cap_mib": args.cap_mib,
                "gpu_model": device.name,
            },
        )
    except Exception as exc:
        write(
            args.output / "attempt-failure.json",
            {
                "part": args.part,
                "kind": type(exc).__name__,
                "message": str(exc),
                "cap_mib": args.cap_mib,
                "elapsed_seconds": time.perf_counter() - start,
            },
        )
        raise


if __name__ == "__main__":
    main()
