"""Evaluate a frozen VizWiz subset with the existing prompt, adapter, and VQA scorer."""

import json
import pdb
from statistics import mean
from types import SimpleNamespace

from PIL import Image
import torch

from fit_widths import sha256, write_json


def evaluate_model(model_path, model, output, data_root):
    from lmms_eval.tasks.vizwiz_vqa.utils import vizwiz_vqa_doc_to_text, vizwiz_vqa_process_results
    from models import LMMClass as adapter

    plan = data_root / "manifest.json"
    manifest = json.loads(plan.read_text())
    items = manifest["items"]
    assert len(items) == manifest["n"] == 512
    assert len({r["image"] for r in items}) == len(items)
    assert all(len(r["answers"]) == 10 for r in items)
    wrapped = adapter.LMMClass(str(model_path), model)
    adapter_progress = adapter.tqdm
    adapter.tqdm = lambda *a, **kw: adapter_progress(*a, **{**kw, "disable": True})

    def abort():
        raise FloatingPointError("Author decoder reached a non-finite hidden state")

    def visual(doc):
        with Image.open(data_root / "images" / doc["image"]) as raw:
            return [raw.convert("RGB")]

    pdb.set_trace = abort
    task, split = "vizwiz_vqa_val", "val"
    wrapped.task_dict[task] = {split: items}
    post = "\nWhen the provided information is insufficient, respond with 'Unanswerable'." \
           "\nAnswer the question using a single word or phrase."
    scores = []
    with (output / "predictions.jsonl").open("x") as prediction, (output / "failures.jsonl").open("x") as errors:
        for idx, row in enumerate(items):
            prompt = vizwiz_vqa_doc_to_text(row, {"post_prompt": post})
            request = SimpleNamespace(args=(prompt, {"max_new_tokens": 128, "until": ["ASSISTANT:"]},
                                            visual, idx, task, split))
            try:
                answer, = wrapped.generate_until([request])
            except (FloatingPointError, torch.OutOfMemoryError) as exc:
                errors.write(json.dumps({"id": idx, "image": row["image"], "error": str(exc)}) + "\n")
                errors.flush()
                if isinstance(exc, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
                answer = ""
            doc = {"answers": [value["answer"] for value in row["answers"]],
                   "question_id": row["image"].removesuffix(".jpg")}
            metric = vizwiz_vqa_process_results(doc, [answer])["exact_match"]
            result = {"doc_id": idx, "image": row["image"], "score": metric, "answer": answer,
                      "answerable": bool(row["answerable"])}
            scores.append(result)
            prediction.write(json.dumps(result, ensure_ascii=False) + "\n")
            prediction.flush()
            if (idx+1) % 25 == 0:
                print("VizWiz evaluated", idx+1, len(items), flush=True)
    report = {"dataset": task, "n": len(scores), "manifest_sha256": sha256(plan),
              "score": mean(s["score"] for s in scores),
              "score_answerable": mean(s["score"] for s in scores if s["answerable"]),
              "score_unanswerable": mean(s["score"] for s in scores if not s["answerable"])}
    write_json(output / "summary.json", report)
    print(json.dumps(report), flush=True)
