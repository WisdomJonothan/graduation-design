"""Audit the equal-group-size comparisons on 128 disjoint images."""
import json
import sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
plan=json.loads((root/"plan.json").read_text())
ids=plan["original_doc_ids"]
assert len(ids)==len(set(plan["image_ids"]))==128
groups=["calA8-group64","calA8-shared","calA8-modal"]
records={}
for group in groups:
    folder=root/group
    score=[json.loads(line) for line in (folder/"per_question_scores.jsonl").read_text().splitlines()]
    score.sort(key=lambda r:r["doc_id"])
    assert [r["original_doc_id"] for r in score]==ids
    assert [r["question_id"] for r in score]==plan["question_ids"]
    values=np.array([r["score"] for r in score])
    summary=json.loads((folder/"summary.json").read_text())
    assert np.isclose(values.mean(),summary["results"]["textvqa_val"]["exact_match,none"])
    failures=(folder/"failures.jsonl").read_text().splitlines()
    records[group]={"score":float(values.mean()*100),"failures":len(failures),"values":values}
rng=np.random.default_rng(20261203)
indices=rng.integers(0,len(ids),size=(20000,len(ids)))
comparisons={}
for improved,control in [(groups[1],groups[0]),(groups[2],groups[0]),(groups[2],groups[1])]:
    delta=records[improved]["values"]-records[control]["values"]
    draws=100*delta[indices].mean(axis=1)
    comparisons[improved+" vs "+control]=dict(gain_pp=float(delta.mean()*100),
        wins=int((delta>0).sum()),losses=int((delta<0).sum()),
        paired_bootstrap_95ci_pp=np.quantile(draws,[.025,.975]).tolist(),
        bonferroni_three_comparisons_ci_pp=np.quantile(draws,[.05/6,1-.05/6]).tolist())
result=dict(scores={k:{n:v for n,v in r.items() if n!="values"} for k,r in records.items()},
            comparisons=comparisons,questions=len(ids),bootstrap_replicates=len(indices),
            scope="One question per held-out image; fixed scale grouping size, model weights, existing CMC and evaluation protocol.")
(root/"group128-paired-audit.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
