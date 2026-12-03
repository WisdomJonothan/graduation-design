from pathlib import Path
from statistics import mean, median
import hashlib
import json
import sys

root = Path(sys.argv[1])
groups = sys.argv[2:] or ["bf16","native","shared","split"]
ids = json.loads((root/"plan.json").read_text())["original_doc_ids"]

def records(file):
    return [json.loads(line) for line in file.read_text().splitlines()]

def unique(items, column):
    mapping = {int(r[column]):r for r in items}
    assert len(mapping) == len(items)
    return mapping

summary = {}
datasets = {}
for group in groups:
    folder = root/group
    scores = unique(records(folder/"per_question_scores.jsonl"),"doc_id")
    traces = unique(records(folder/"token_trace.jsonl"),"doc_id")
    predictions = unique(records(folder/"predictions.jsonl"),"doc_id")
    assert sorted(scores) == sorted(predictions) == list(range(len(ids)))
    failures = {i for i,row in predictions.items() if row["failure"]}
    assert set(traces) == set(scores)-failures
    samples = json.loads((folder/"samples.json").read_text())["textvqa_val"]
    assert all(scores[i]["score"]==row["exact_match"] and scores[i]["original_doc_id"]==ids[i]
               for i,row in enumerate(samples))
    rows = []
    for i in range(len(ids)):
        trace = traces.get(i)
        tokens = trace["output_ids"] if trace else []
        rows.append(dict(original_doc_id=ids[i],question_id=scores[i]["question_id"],
                         score=scores[i]["score"],prediction=predictions[i]["prediction"],
                         failed=i in failures,length=len(tokens),first=tokens[0] if tokens else None,
                         input_hash=hashlib.sha256(json.dumps(trace["input_ids"]).encode()).hexdigest() if trace else None,
                         cap=len(tokens)==128,eos=151645 in tokens))
    datasets[group] = rows
    summary[group] = dict(score=round(mean(r["score"] for r in rows)*100,5),count=len(rows),failures=len(failures),
                          cap=sum(r["cap"] for r in rows),median_length=median(r["length"] for r in rows),
                          eos=sum(r["eos"] for r in rows))
for group,rows in datasets.items():
    if "bf16" in datasets:
        ref = datasets["bf16"]
        for a,b in zip(rows,ref):
            assert a["question_id"]==b["question_id"]
            if not (a["failed"] or b["failed"]):
                assert a["input_hash"]==b["input_hash"]
        summary[group]["bf16_first_token_matches"] = sum(not (a["failed"] or b["failed"]) and a["first"]==b["first"] for a,b in zip(rows,ref))
    if "native" in datasets:
        ref = datasets["native"]
        summary[group]["wins_vs_native"] = sum(a["score"]>b["score"] for a,b in zip(rows,ref))
        summary[group]["losses_vs_native"] = sum(a["score"]<b["score"] for a,b in zip(rows,ref))
report = dict(summary=summary,rows=datasets)
target = root/("audit-"+"-".join(groups)+".json")
target.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(summary, indent=2))
