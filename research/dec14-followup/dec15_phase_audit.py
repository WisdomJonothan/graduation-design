"""Analyze matched phase comparisons after both runs pass exact replay checks."""
import json
import time
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
pairs = ['draw1-seed3', 'draw2-seed4']
while not (base/'dec15-phase128-results.json').exists():
    time.sleep(60)
results = {}
for pair in pairs:
    work = base / ('phase128-'+pair)
    questions = json.loads((work/'plan.json').read_text())['question_ids']
    if results:
        assert questions == prior
    prior = questions
    scores = {}
    for version in ['MM','BM','MB','BB']:
        path = work/'out-v1'/version
        assert not (path/'failures.jsonl').read_text().strip()
        rows = [json.loads(line) for line in (path/'per_question_scores.jsonl').read_text().splitlines()]
        assert len(rows)==len(questions)==128
        by_id = {r['question_id']:r['score'] for r in rows}
        scores[version] = np.array([by_id[q] for q in questions])
    results[pair] = scores

rng = np.random.default_rng(20261215)
draws = rng.integers(0,128,(10000,128))
report = {}
for method in ('BM','MB','BB'):
    effects = []
    details = {}
    for pair, scores in results.items():
        diff = scores[method] - scores['MM']
        effects.append(diff)
        details[pair] = dict(change=100*float(diff.mean()), wins=int((diff>0).sum()), losses=int((diff<0).sum()))
    average = np.mean(effects,axis=0)
    report[method] = dict(per_group=details, average=100*float(average.mean()),
        both_positive=all(d.mean()>0 for d in effects),
        paired_ci95=np.quantile(100*average[draws].mean(axis=1),[.025,.975]).tolist(),
        improved_both=int(((effects[0]>0)&(effects[1]>0)).sum()),
        declined_both=int(((effects[0]<0)&(effects[1]<0)).sum()))
target=base/'dec15-phase128-paired.json'
target.write_text(json.dumps(report,indent=2)+'\n')

