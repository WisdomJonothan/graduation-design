"""Compare completed W4A4 runs on groups defined without model answers."""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

from summarize_six_pairs import ROOT, collect, ids, images, sources

dataset = Path('/homeC/wujiaheng/masquant-repro/data/textvqa-val')
references = {}
for file in sorted(dataset.glob('validation-*.parquet')):
    for row in pq.read_table(file, columns=['question_id', 'answers']).to_pylist():
        candidates = Counter(
            tuple(re.findall(r"\b[\w]+(?:'[\w]+)*\b", answer.lower()))
            for answer in row['answers']
        )
        references[str(row['question_id'])] = len(candidates.most_common(1)[0][0])

runs = {
    'draw1-seed3': (1, 3, ('author', 'mean', 'bt25')),
    'draw2-seed4': (2, 4, ('mean', 'bt25')),
}
results = {}
frozen_inputs = None
for label, (draw, seed, arms) in runs.items():
    scores = {}
    for arm in arms:
        scores[arm], trace = collect(sources(draw, seed, arm))
        if frozen_inputs is None:
            frozen_inputs = trace
        assert trace == frozen_inputs, (label, arm)
    image_tokens = []
    for q in ids:
        patches = trace[q]['pixel_values']['shape'][0]
        assert patches % 4 == 0
        image_tokens.append(patches//4)
    tokens = np.array(image_tokens)
    lengths = np.array([references[q] for q in ids])
    assert min(lengths) > 0
    low, high = np.quantile(tokens, [1/3, 2/3], method='nearest')
    groups = {
        'all': np.ones(len(ids),dtype=bool),
        'reference_one_word': lengths==1,
        'reference_two_words': lengths==2,
        'reference_three_or_more_words': lengths>=3,
        'vision_tokens_low': tokens<=low,
        'vision_tokens_middle': (tokens>low)&(tokens<=high),
        'vision_tokens_high': tokens>high,
    }
    results[label] = dict(vision_token_cuts=[int(low),int(high)], groups={})
    for name, selected in groups.items():
        if not np.any(selected):
            continue
        values = {arm: 100*float(array[selected].mean()) for arm,array in scores.items()}
        delta = (scores['bt25']-scores['mean'])[selected]
        result = dict(questions=int(selected.sum()), scores=values,
                      bt25_minus_mean=100*float(delta.mean()))
        clusters = {}
        for ix in np.flatnonzero(selected):
            clusters.setdefault(images[ix],[]).append(scores['bt25'][ix]-scores['mean'][ix])
        sums = np.array([sum(v) for v in clusters.values()])
        counts = np.array([len(v) for v in clusters.values()])
        rng = np.random.default_rng(20261214)
        comparisons = []
        for _ in range(50):
            draw_index = rng.integers(0,len(sums),(200,len(sums)))
            comparisons.extend(100*sums[draw_index].sum(1)/counts[draw_index].sum(1))
        result['images'] = len(clusters)
        result['paired_ci95'] = np.quantile(comparisons,[.025,.975]).tolist()
        results[label]['groups'][name] = result
out = dict(scope='Exploratory, fixed groups independent of generated answers; no multiple-comparison adjustment',
           reference_rule='most frequent annotated answer after lowercasing and word splitting',
           image_rule='patch rows divided by squared spatial merge size 2',
           results=results)
(ROOT/'experiment-2-independent-groups.json').write_text(json.dumps(out,indent=2)+'\n')
for label, value in results.items():
    print(label, value['vision_token_cuts'])
    for name, record in value['groups'].items():
        print(name, record['questions'], round(record['bt25_minus_mean'],2))

