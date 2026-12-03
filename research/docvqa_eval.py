"""Evaluate the official DocVQA task and record answer-content token loss."""

import hashlib
import json
from pathlib import Path
import pdb
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import lmms_eval
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from author_eval import TaskManager, evaluator
from models import LMMClass as adapter


TASK = "docvqa_val"


def content_loss(model, prompt, tokenizer, answer):
    prefix = prompt["input_ids"]
    ids = tokenizer(answer, add_special_tokens=False, return_tensors="pt").input_ids.to(prefix.device)
    size = ids.shape[-1]
    if size == 0:
        raise ValueError("Reference answer has no tokens")
    inputs = {key: prompt[key] for key in ("pixel_values", "image_grid_thw")}
    inputs["input_ids"] = torch.cat((prefix, ids), dim=-1)
    mask = prompt.get("attention_mask", torch.ones_like(prefix))
    inputs["attention_mask"] = torch.cat((mask, mask.new_ones(ids.shape)), dim=-1)

    def answer_positions(_module, args):
        return (args[0][:, -size - 1:-1],)

    handle = model.lm_head.register_forward_pre_hook(answer_positions)
    try:
        logits = model(**inputs, use_cache=False).logits
    finally:
        handle.remove()
    assert logits.shape[:2] == ids.shape
    values = F.cross_entropy(logits.float().flatten(0, 1), ids.flatten(), reduction="none")
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite answer likelihood")
    return {"length": size, "first_token_nll": float(values[0]), "mean_answer_nll": float(values.mean())}


def evaluate_model(model_path, model, output, data):
    parquet = data / "page-sample.parquet"
    manifest = json.loads((data / "plan.json").read_text())
    rows = pq.read_table(parquet, columns=["questionId", "answers"]).to_pylist()
    assert [r["questionId"] for r in rows] == manifest["question_ids"]
    shutil.copyfile(data / "plan.json", output / "holdout_manifest.json")
    wrapper = adapter.LMMClass(str(model_path), model)
    generate = model.generate
    original = adapter.LMMClass.generate_until
    original_trace = pdb.set_trace
    context = {}

    def abort():
        raise FloatingPointError("Non-finite hidden state in the author decoder")

    @torch.inference_mode()
    def measured(*args, **kwargs):
        assert kwargs["max_new_tokens"] == 32 and kwargs["use_cache"] and not kwargs["do_sample"]
        generated = generate(*args, **kwargs)
        tokens = kwargs["input_ids"]
        context["prompt_sha256"] = hashlib.sha256(tokens.detach().cpu().numpy().tobytes()).hexdigest()
        context["output_ids"] = generated[0, tokens.shape[-1]:].detach().cpu().tolist()
        answer = next(a.strip() for a in rows[context["doc_id"]]["answers"] if a.strip())
        try:
            context["likelihood"] = content_loss(model, kwargs, wrapper.tokenizer, answer)
        except (torch.OutOfMemoryError, FloatingPointError) as error:
            context["failure"] = {"phase": "teacher_forcing", "error": type(error).__name__, "detail": str(error)}
            if isinstance(error, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
        return generated

    def logged(self, requests):
        responses = []
        with (
            (output / "predictions.jsonl").open("x", encoding="utf-8") as pred,
            (output / "failures.jsonl").open("x", encoding="utf-8") as fails,
            (output / "token_trace.jsonl").open("x", encoding="utf-8") as trace,
        ):
            for i, req in enumerate(requests, 1):
                doc_id = int(req.args[3])
                context.clear()
                context.update(doc_id=doc_id, question_id=rows[doc_id]["questionId"], failure=None)
                try:
                    response, = original(self, [req])
                except (torch.OutOfMemoryError, FloatingPointError) as error:
                    context["failure"] = {"phase": "generate", "error": type(error).__name__, "detail": str(error)}
                    response = ""
                    if isinstance(error, torch.OutOfMemoryError):
                        torch.cuda.empty_cache()
                if context["failure"]:
                    fails.write(json.dumps({"doc_id": doc_id, **context["failure"]}) + "\n")
                    fails.flush()
                pred.write(json.dumps({"doc_id": doc_id, "prediction": response, "failure": context["failure"]},
                                      ensure_ascii=False) + "\n")
                trace.write(json.dumps(context) + "\n")
                pred.flush()
                trace.flush()
                responses.append(response)
                if i % 20 == 0:
                    print(f"DocVQA {i}/{len(requests)}", flush=True)
        return responses

    source = Path(lmms_eval.__file__).resolve().parent / "tasks/docvqa"
    template_name = "_default_template_docvqa_yaml"
    template = (source / template_name).read_text()
    original_data = "dataset_path: lmms-lab/DocVQA\ndataset_name: DocVQA\ndataset_kwargs:\n  token: True"
    local_data = "dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    validation: " + json.dumps(str(parquet))
    assert template.count(original_data) == 1
    with TemporaryDirectory(dir=output) as temp:
        task_dir = Path(temp)
        (task_dir / template_name).write_text(template.replace(original_data, local_data, 1))
        for f in ("docvqa_val.yaml", "utils.py"):
            shutil.copyfile(source / f, task_dir / f)
        model.generate, adapter.LMMClass.generate_until, pdb.set_trace = measured, logged, abort
        try:
            result = evaluator.simple_evaluate(
                model=wrapper, tasks=[TASK], num_fewshot=0, batch_size=1, limit=len(rows),
                log_samples=True, task_manager=TaskManager(include_path=str(task_dir), include_defaults=False),
                cli_args=SimpleNamespace(output_path=str(output), process_with_media=False),
            )
        finally:
            model.generate, adapter.LMMClass.generate_until, pdb.set_trace = generate, original, original_trace
    samples = result.pop("samples")
    assert sorted(int(r["doc_id"]) for r in samples[TASK]) == list(range(len(rows)))
    result["execution"] = {"template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                           "dataset": manifest["dataset"], "revision": manifest["revision"],
                           "dtype": str(model.dtype), "attention": model.config._attn_implementation,
                           "answer_likelihood": "First listed nonempty reference; answer tokens only; no EOS"}
    for name, content in (("samples", samples), ("summary", result)):
        (output / f"{name}.json").write_text(json.dumps(content, ensure_ascii=False, indent=2, default=str),
                                              encoding="utf-8")
    print(result["results"], flush=True)
