import json
from pathlib import Path
import sys

import numpy as np

stage = Path(sys.argv[1])
def read(path):
    return json.loads(path.read_text())
def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
spec = read(stage / 'registered.json')
protocol = stage.parent.parent
target = read(protocol / 'experiment-2-frozen1000.json')
questions = dict(zip(target['question_ids'], target['original_doc_ids'], strict=True))
images = dict(zip(target['question_ids'], target['image_ids'], strict=True))
keep = set(read(protocol / 'clean-membership.json')['repeat_retained'])
points = {}
scores = {}
reference_inputs = None
for arm in ('author-high','mean-high','bt25-high'):
    previous = Path(spec['source_directory']) / (spec['source_prefix'] + arm)
    follow = stage / f'out-{arm}'
    combined = {}
    traces = {}
    for path, count in ((previous, 1000), (follow, 176)):
        marker = read(path / 'done.json')
        assert marker['verified'] and marker['questions'] == count
        assert not rows(path / 'failures.jsonl')
        for record, trace in zip(rows(path / 'per_question_scores.jsonl'),
                                 rows(path / 'input_tensor_trace.jsonl'), strict=True):
            qid = record['question_id']
            assert qid == trace['question_id']
            if path == previous and str(qid) not in keep:
                continue
            assert qid not in combined and record['original_doc_id'] == trace['original_doc_id'] == questions[qid]
            combined[qid] = record['score']
            traces[qid] = trace['inputs']
    assert combined.keys() == questions.keys()
    assert reference_inputs is None or traces == reference_inputs
    reference_inputs = traces
    scores[arm] = combined
    points[arm] = 100 * float(np.mean(list(combined.values())))
pairs = {}
for candidate, baseline in (('mean-high','author-high'),('bt25-high','mean-high')):
    clusters = {}
    for qid, image in images.items():
        clusters.setdefault(image, []).append(scores[candidate][qid] - scores[baseline][qid])
    sums = np.array([sum(v) for v in clusters.values()])
    counts = np.array([len(v) for v in clusters.values()])
    rng = np.random.default_rng(20261214)
    samples = []
    for _ in range(50):
        indices = rng.integers(0, len(counts), (200, len(counts)))
        samples.extend(100 * sums[indices].sum(axis=1) / counts[indices].sum(axis=1))
    pairs[f'{candidate} minus {baseline}'] = dict(delta=points[candidate]-points[baseline],
                                                 ci95=np.quantile(samples,[.025,.975]).tolist())
payload = dict(questions=1000, reused=824, new=176, identical_inputs=True, scores=points, effects=pairs)
with (stage / 'paired-summary.json').open('x') as stream:
    json.dump(payload, stream, indent=2)
    stream.write('\n')

