"""Inventory and rescore the completed ScienceQA study without new inference."""

import hashlib
import inspect
import json
from pathlib import Path

import pyarrow.parquet as pq
from lmms_eval.tasks.scienceqa import utils

BASE = Path("/homeB/wujiaheng")
DATA = BASE/"masquant-data/ScienceQA-69dd4d6/scienceqa-test.parquet"
METHODS = {
    "dense_bf16": BASE/"masquant-scienceqa-20261201/bf16-full",
    "old_rotated_a4_maskfixed": BASE/"masquant-full-w4a4-20261201/strict-science4241-maskfixed",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    table = pq.read_table(DATA,columns=["image"])
    flags = table["image"].is_valid().to_pylist()
    assert len(flags)==4241 and sum(flags)==2017
    report = {"scope":"Completed older study runs; old rotation is not the present group64 method.",
              "questions":4241,"image_questions":2017,"text_only_questions":2224,
              "dataset_sha256":sha(DATA),"official_scoring_source":inspect.getsourcefile(utils),
              "official_scoring_sha256":sha(Path(inspect.getsourcefile(utils))),
              "generation_scope":"Existing study uses max_new_tokens=128; installed task YAML default is 16. "
                                 "These are not asserted to be an exact reproduction of paper Table 1.",
              "methods":{}}
    docs = None
    for name,folder in METHODS.items():
        summary,manifest = read(folder/"summary.json"),read(folder/"manifest.json")
        assert manifest["subset"]=="all" and manifest["original_doc_ids"]==list(range(4241))
        assert manifest["max_new_tokens"]==128 and manifest["dtype"]=="torch.bfloat16"
        samples = read(folder/"samples.json")["scienceqa"]
        samples.sort(key=lambda row:row["doc_id"])
        assert [row["doc_id"] for row in samples]==list(range(4241))
        progress = [json.loads(line) for line in (folder/"progress.jsonl").read_text().splitlines()]
        assert len(progress)==4241 and [row["original_doc_id"] for row in progress]==list(range(4241))
        failures = sum(row["failure"] is not None for row in progress)
        scores = []
        for row,pred in zip(samples,progress):
            assert row["filtered_resps"]==[pred["prediction"]]
            score = utils.sqa_process_results(row["doc"],row["filtered_resps"])["exact_match"]
            assert score==row["exact_match"]
            scores.append(float(score))
        current_docs = [row["doc"] for row in samples]
        if docs is None:
            docs = current_docs
        assert current_docs==docs
        accuracy = sum(scores)/len(scores)
        assert abs(accuracy-summary["results"]["scienceqa"]["exact_match,none"])<1e-12
        report["methods"][name] = {"score_percent":100*accuracy,"failures":failures,
            "image_score_percent":100*sum(v for v,image in zip(scores,flags) if image)/2017,
            "text_score_percent":100*sum(v for v,image in zip(scores,flags) if not image)/2224,
            "run_id":manifest["run_id"],"source":str(folder),
            "source_sha256":{n:sha(folder/n) for n in ["manifest.json","summary.json","samples.json","progress.jsonl"]}}
    path = BASE/"masquant-budget-20261202/existing-scienceqa-audit.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
