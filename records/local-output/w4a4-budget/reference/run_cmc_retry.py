import json
import pdb
from pathlib import Path
import runpy

import torch

from author_eval import ROOT, evaluate_model
from models import LMMClass as adapter_module


class NonFiniteHiddenStates(FloatingPointError):
    pass


def abort_sample():
    raise NonFiniteHiddenStates("Author decoder detected NaN hidden states")


pdb.set_trace = abort_sample
original = adapter_module.LMMClass.generate_until
progress = adapter_module.tqdm


def quiet_progress(*args, **kwargs):
    kwargs["disable"] = True
    return progress(*args, **kwargs)


adapter_module.tqdm = quiet_progress


def generate_until(self, requests):
    responses = []
    for number, request in enumerate(requests, 1):
        question, _, _, doc_id, task, split = request.args
        issue = None
        try:
            response, = original(self, [request])
        except (NonFiniteHiddenStates, torch.OutOfMemoryError) as error:
            issue = {"doc_id": doc_id, "task": task, "split": split,
                     "question": question, "error": type(error).__name__,
                     "detail": str(error)}
            response = ""
        if issue is not None:
            with failure_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(issue, ensure_ascii=False) + "\n")
            if issue["error"] == "OutOfMemoryError":
                torch.cuda.empty_cache()
            print(f"Failed OCRBench doc {doc_id}: {issue['error']}", flush=True)
        with prediction_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"doc_id": doc_id, "prediction": response, "failure": issue},
                                    ensure_ascii=False) + "\n")
        responses.append(response)
        if number % 25 == 0:
            print(f"OCRBench evaluated {number}/{len(requests)} requests", flush=True)
    return responses


output = ROOT / "results" / "author-w4a8-continuation-full"
output.mkdir(parents=True, exist_ok=True)
failure_log = output / "failures.jsonl"
prediction_log = output / "predictions.jsonl"
for log in (failure_log, prediction_log):
    log.touch(exist_ok=False)
adapter_module.LMMClass.generate_until = generate_until
import main

def evaluate(llm, args, logger):
    return evaluate_model(args.model, llm.model, label="w4a8-continuation")

main.evaluate = evaluate
runpy.run_path(str(ROOT / "author/masquant/infer_mas.py"), run_name="__main__")
