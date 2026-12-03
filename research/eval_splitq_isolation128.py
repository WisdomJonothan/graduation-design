"""Evaluate an isolated-branch precision intervention from unfused SplitQ weights."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch

from splitq_isolation_intervention import install, tensor_digest


SOURCE = Path("/homeB/wujiaheng/masquant-splitq-stage-20261202")
PROJECT = Path.home() / "masquant-repro"


def write(path, value):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-bits", type=int, choices=(4, 8), required=True)
    parser.add_argument("--activation-bits", type=int, choices=(4, 8), required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap-mib", type=int, default=18500)
    args = parser.parse_args()
    assert not args.output.exists()
    plan = json.loads(args.plan.read_text())
    ids = plan["original_doc_ids"]
    assert sorted(set(ids)) == ids and len(ids) == 128
    torch.set_num_threads(4)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.cap_mib * 2**20 / total))
    spec = importlib.util.spec_from_file_location("native_partition", SOURCE / "splitq_parallel_eval.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native.install_partition(ids)
    factors = install(args.weight_bits, args.activation_bits)
    from splitq import evaluate
    from splitq.evaluation import qwen

    original = qwen.SplitQQwenEval.generate_until

    def logged(self, requests):
        predictions = []
        model = self.model
        original_generate = model.generate
        context = {}

        def generate(*positional, **kwargs):
            assert not positional
            assert kwargs["max_new_tokens"] == 128 and not kwargs["do_sample"]
            context["inputs"] = {key: {"sha256": tensor_digest(kwargs[key]), "shape": list(kwargs[key].shape),
                                        "dtype": str(kwargs[key].dtype)}
                                  for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
            context["generation"] = {key: kwargs[key] for key in
                                     ("eos_token_id", "pad_token_id", "do_sample", "temperature", "top_p",
                                      "num_beams", "max_new_tokens", "use_cache")}
            generated = original_generate(**kwargs)
            prefix = kwargs["input_ids"].shape[-1]
            context["output_ids"] = generated[0, prefix:].cpu().tolist()
            return generated

        def finite(_module, _inputs, logits):
            if not torch.isfinite(logits[:, -1]).all():
                raise FloatingPointError("Nonfinite SplitQ last-token logits")

        handle = model.lm_head.register_forward_hook(finite)
        model.generate = generate
        try:
            with (args.output / "predictions.jsonl").open("x") as pred, \
                 (args.output / "token_trace.jsonl").open("x") as trace, \
                 (args.output / "failures.jsonl").open("x") as failed:
                for request in requests:
                    doc_id = int(request.args[3])
                    context.clear()
                    context.update(doc_id=doc_id, original_doc_id=ids[doc_id])
                    try:
                        answer, = original(self, [request])
                    except (torch.OutOfMemoryError, FloatingPointError) as error:
                        failed.write(json.dumps({**context, "failure": type(error).__name__, "message": str(error)}) + "\n")
                        failed.flush()
                        raise
                    pred.write(json.dumps({"doc_id": doc_id, "original_doc_id": ids[doc_id], "prediction": answer}) + "\n")
                    trace.write(json.dumps(context) + "\n")
                    pred.flush()
                    trace.flush()
                    predictions.append(answer)
        finally:
            model.generate = original_generate
            handle.remove()
        return predictions

    qwen.SplitQQwenEval.generate_until = logged
    start = time.perf_counter()
    sys.argv = ["splitq.evaluate", "--checkpoint", str(SOURCE / "author-default-w4a4"),
                "--model-path", str(PROJECT / "models/Qwen2.5-VL-3B-Instruct"), "--tasks", "textvqa_val",
                "--cache-root", str(SOURCE / "task-snapshots"), "--output-dir", str(args.output)]
    evaluate.main()
    assert len(factors) == 252
    assert not (args.output / "failures.jsonl").read_text().strip()
    samples = json.loads((args.output / "samples_textvqa_val.json").read_text())
    samples.sort(key=lambda row: row["doc_id"])
    assert len(samples) == 128 and [row["doc"]["question_id"] for row in samples] == plan["question_ids"]
    write(args.output / "fusion-audit.json", {"source": "Each arm restores the same unfused checkpoint independently",
                                               "projections": factors})
    main_parameters = sum(row["main_parameters"] for row in factors)
    isolated_parameters = sum(row["isolated_parameters"] for row in factors)
    write(args.output / "intervention-done.json", {
        "isolated_weight_bits": args.weight_bits, "isolated_activation_bits": args.activation_bits,
        "main_weight_and_activation_bits": 4, "floating_auxiliaries": "Original CWS/MAC unchanged",
        "main_parameters": main_parameters, "isolated_parameters": isolated_parameters,
        "logical_decoder_weight_bits": 4 * main_parameters + args.weight_bits * isolated_parameters,
        "effective_decoder_weight_bits": (4 * main_parameters + args.weight_bits * isolated_parameters) /
                                         (main_parameters + isolated_parameters),
        "source_checkpoint": str(SOURCE / "author-default-w4a4"), "plan": plan,
        "seconds_including_load_and_fusion": time.perf_counter() - start,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "failures": 0})


if __name__ == "__main__":
    main()
