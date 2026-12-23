import json
from pathlib import Path
from statistics import median
import numpy as np

root = Path('.')
pair = 'draw1-seed3'
plan = json.loads((root/'experiment-2-frozen1000.json').read_text())
questions = plan['question_ids']
images = dict(zip(questions, plan['image_ids'], strict=True))

def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def arm(name):
    sources = [root/'experiment-2-screening'/f'{pair}-{name}'/'out',
               root/f'experiment-2-{pair}-full'/name/'out']
    data = {}
    for directory in sources:
        assert not (directory/'failures.jsonl').read_text().strip()
        scores = load(directory/'per_question_scores.jsonl')
        logits = {r['doc_id']:r for r in load(directory/'token_trace.jsonl')}
        inputs = {r['doc_id']:r for r in load(directory/'input_tensor_trace.jsonl')}
        assert len(scores) == len(logits) == len(inputs)
        for r in scores:
            q = r['question_id']
            tok = logits[r['doc_id']]
            inp = inputs[r['doc_id']]
            assert q not in data and inp['question_id'] == q
            output = tok['output_ids']
            data[q] = dict(score=r['score'], count=len(output),
                           cap=len(output)==128, eos=bool(tok['eos_positions']), inputs=inp['inputs'])
    assert set(data) == set(questions)
    return data

mean, blend = arm('mean'), arm('bt25')
assert all(mean[q]['inputs']==blend[q]['inputs'] for q in questions)
difference = {q:blend[q]['score']-mean[q]['score'] for q in questions}
groups = {}
for q in questions:
    groups.setdefault(images[q], []).append(difference[q])
sums = np.array([sum(v) for v in groups.values()])
sizes = np.array([len(v) for v in groups.values()])
rng = np.random.default_rng(20261214)
samples = []
for _ in range(50):
    picked = rng.integers(len(sums), size=(200,len(sums)))
    samples.extend(100*sums[picked].sum(axis=1)/sizes[picked].sum(axis=1))
def report(records):
    return dict(score=100*float(np.mean([v['score'] for v in records.values()])),
                median_generated_tokens=median(v['count'] for v in records.values()),
                output_cap_count=sum(v['cap'] for v in records.values()),
                eos_count=sum(v['eos'] for v in records.values()))
payload = dict(questions=len(questions), images=len(groups), mean=report(mean), bt25=report(blend),
               delta_points=100*float(np.mean(list(difference.values()))),
               improved=sum(d>0 for d in difference.values()), worse=sum(d<0 for d in difference.values()),
               unchanged=sum(d==0 for d in difference.values()),
               ci95=np.quantile(samples,[.025,.975]).tolist(),
               scope='Exploratory same-input report while author arm finishes')
with Path('experiment-2-draw1-seed3-mean-vs-blend.json').open('w') as out:
    json.dump(payload, out, indent=2)
print(json.dumps(payload,indent=2))

cap_groups = {}
for question in questions:
    pooled = mean[question]
    mixed = blend[question]
    label = f"mean_{int(pooled['cap'])}_blend_{int(mixed['cap'])}"
    group = cap_groups.setdefault(label, dict(questions=0, improved=0, worse=0, net_points=0))
    delta = difference[question]
    group['questions'] += 1
    group['improved'] += int(delta > 0)
    group['worse'] += int(delta < 0)
    group['net_points'] += delta * 100 / len(questions)
assert abs(sum(group['net_points'] for group in cap_groups.values())-payload['delta_points']) < 1e-9
Path('experiment-2-draw1-seed3-length-cap-audit.json').write_text(json.dumps(cap_groups, indent=2)+'\n')
