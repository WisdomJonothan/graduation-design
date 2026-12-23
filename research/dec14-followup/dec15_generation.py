"""Paired descriptive audit of first-token changes and length caps across calibration draws."""
from pathlib import Path
import json
import time
from summarize_six_pairs import ROOT, ids, sources, collect, rows

def outputs(draw, seed, arm):
    entries = sources(draw, seed, arm)
    scores, traces = collect(entries)
    tokens = {}
    for directory, eligible, _ in entries:
        questions = {row['doc_id']:str(row['question_id'])
                     for row in rows(directory/'per_question_scores.jsonl')}
        for row in rows(directory/'token_trace.jsonl'):
            q = questions[row['doc_id']]
            if q not in traces or (eligible is not None and q not in eligible):
                continue
            assert q not in tokens and row['output_ids']
            tokens[q] = row['output_ids']
    assert set(tokens)==set(ids)
    return scores, traces, tokens

def compare(left, right):
    a, ta, xa = left
    b, tb, xb = right
    assert ta == tb
    categories = {}
    for q, change in zip(ids, b-a, strict=True):
        if xa[q] == xb[q]:
            assert change == 0
            name = 'same_output'
        elif xa[q][0] != xb[q][0]:
            name = 'first_token_changed'
        else:
            name = 'later_tokens_changed'
        item = categories.setdefault(name, dict(count=0, wins=0, losses=0, contribution=0))
        item['count'] += 1
        item['wins'] += int(change>0)
        item['losses'] += int(change<0)
        item['contribution'] += float(change)*100/len(ids)
    assert abs(sum(v['contribution'] for v in categories.values())-100*(b-a).mean())<1e-6
    return dict(score_before=100*float(a.mean()),score_after=100*float(b.mean()),
                capped_before=sum(len(x)==128 for x in xa.values()),
                capped_after=sum(len(x)==128 for x in xb.values()), groups=categories)

def audit(arm1,arm2):
    result={}
    for draw in (1,2):
        for seed in (2,3,4):
            result[f'draw{draw}-seed{seed}'] = compare(outputs(draw,seed,arm1),outputs(draw,seed,arm2))
    target=ROOT/f'dec15-{arm1}-to-{arm2}-generation.json'
    target.write_text(json.dumps(result,indent=2)+'\n')
    for name,row in result.items():
        print(name,row['capped_before'],row['capped_after'],
              {k:round(v['contribution'],2) for k,v in row['groups'].items()}, flush=True)

if __name__ == '__main__':
    audit('mean','bt25')
    while not (ROOT/'dec15-target-results.json').exists():
        time.sleep(45)
    audit('author','mean')
    audit('author','bt25')

