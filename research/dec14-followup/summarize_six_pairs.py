"""Summarize the six paired W4A4 comparisons on the same frozen questions."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent
ORIGINAL = Path('/homeB/wujiaheng')
ARMS = ('author', 'mean', 'bt25')
OLD = {
    'author': 'masquant-author-loss-modal-full-20261204',
    'mean': 'masquant-normalized-modal-full-20261204',
    'bt25': 'masquant-bt25-full-20261209',
}

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

plan = read(ROOT / 'experiment-2-frozen1000.json')
ids = list(map(str, plan['question_ids']))
index = dict(zip(ids, plan['original_doc_ids'], strict=True))
assert len(index) == 1000
images = plan['image_ids']
keep = set(read(ROOT / 'clean-membership.json')['repeat_retained'])

def collect(sources):
    """sources contains (directory, optional eligible IDs, expected run size)."""
    scores, traces = {}, {}
    for path, eligible, size in sources:
        if size is not None:
            marker = read(path / 'done.json')
            assert marker['verified'] and marker['questions'] == size, path
            assert not (path / 'failures.jsonl').read_text().strip(), path
        trace = {str(r['question_id']): r for r in rows(path / 'input_tensor_trace.jsonl')}
        for row in rows(path / 'per_question_scores.jsonl'):
            q = str(row['question_id'])
            if q not in index or (eligible is not None and q not in eligible):
                continue
            item = trace[q]
            assert q not in scores and row['original_doc_id'] == item['original_doc_id'] == index[q], (path,q)
            scores[q] = row['score']
            traces[q] = item['inputs']
    assert scores.keys() == index.keys()
    return np.array([scores[q] for q in ids]), traces

def sources(draw, seed, arm):
    if (draw, seed) == (1, 2):
        directory = ORIGINAL / OLD[arm] / 'attempts'
        return [(directory / f'textvqa-{i}.try001/results', None, None) for i in range(10)]
    if draw == 2 and seed in (2, 3):
        prior = (ARCHIVE / 'seed2-matched-20261212/textvqa-1000' if seed == 2
                 else ARCHIVE / 'textvqa-seed3-1000')
        prefix = 'out-' if seed == 2 else 'out-v2-'
        follow = ROOT / 'experiment-2-draw2-extension' / f'seed{seed}' / f'out-{arm}-high'
        return [(prior / f'{prefix}{arm}-high', keep, 1000), (follow, None, 176)]
    pair = f'draw{draw}-seed{seed}'
    pilot = ROOT / 'experiment-2-screening' / f'{pair}-{arm}' / 'out'
    follow = ROOT / f'experiment-2-{pair}-full' / arm / 'out'
    return [(pilot, None, 128), (follow, None, 872)]

def summarize():
    reports, missing, differences = {}, [], []
    reference = None
    for draw in (1, 2):
        for seed in (2, 3, 4):
            pair = f'draw{draw}-seed{seed}'
            arms = {arm: sources(draw, seed, arm) for arm in ARMS}
            for arm, entries in arms.items():
                if not all(size is None or (path / 'done.json').exists() for path, _, size in entries):
                    missing.append(f'{pair}/{arm}')
            if any(item.startswith(pair + '/') for item in missing):
                continue
            values = {arm: collect(entries) for arm, entries in arms.items()}
            assert values['author'][1] == values['mean'][1] == values['bt25'][1], pair
            if reference is None:
                reference = values['author'][1]
            mismatch = sum(reference[q] != values['author'][1][q] for q in ids)
            scores = {arm: 100 * float(data[0].mean()) for arm, data in values.items()}
            mean_diff = values['mean'][0] - values['author'][0]
            blend_diff = values['bt25'][0] - values['mean'][0]
            reports[pair] = dict(scores=scores, mean_minus_author=100*float(mean_diff.mean()),
                                 blend_minus_mean=100*float(blend_diff.mean()),
                                 question_inputs_different_from_first_pair=mismatch)
            differences.append((mean_diff, blend_diff))

    result = dict(questions_per_pair=1000, images=len(set(images)), pairs=reports, pending_arms=missing)
    if not missing:
        effects = np.mean(differences, axis=0)
        groups = {}
        for i, image in enumerate(images):
            groups.setdefault(image, []).append(i)
        counts = np.array([len(g) for g in groups.values()])
        sums = np.array([effects[:, g].sum(axis=1) for g in groups.values()])
        rng = np.random.default_rng(20261214)
        samples = []
        for _ in range(50):
            positions = rng.integers(0, len(counts), (200, len(counts)))
            samples.extend(100 * sums[positions].sum(axis=1) / counts[positions].sum(axis=1)[:, None])
        names = ('mean_minus_author', 'blend_minus_mean')
        result['six_pair_average'] = {
            name: dict(points=100*float(effects[i].mean()),
                       ci95=np.quantile(np.array(samples)[:,i],[.025,.975]).tolist(),
                       positive_pairs=sum(group[name]>0 for group in reports.values()))
            for i, name in enumerate(names)}
        blend = result['six_pair_average']['blend_minus_mean']
        result['passes_blend_gate'] = blend['positive_pairs'] >= 5 and blend['points'] > 1.5
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    options = parser.parse_args()
    previous = None
    while True:
        report = summarize()
        if report != previous:
            target = ROOT / 'experiment-2-six-pair-progress.json'
            temporary = target.with_name(f'.{target.stem}-{os.getpid()}.partial')
            temporary.write_text(json.dumps(report, indent=2) + '\n')
            temporary.replace(target)
            print(json.dumps(report, indent=2), flush=True)
            previous = report
        if not options.wait or not report['pending_arms']:
            break
        time.sleep(180)

if __name__ == '__main__':
    main()

