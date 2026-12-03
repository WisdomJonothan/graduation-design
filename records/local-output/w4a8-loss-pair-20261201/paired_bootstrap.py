"""Compare full lmms-eval samples; use original image URL for TextVQA clusters."""
import argparse
import json
from pathlib import Path
import numpy as np

PAIR = {
    'ocr': ('author-w4a8-continuation-full', 'author-w4a8-eq1-20261201-full', 1000),
    'text': ('author-textvqa-w4a8-full', 'author-textvqa-eq1-w4a8-full', 5000),
}


def load(path, n):
    samples, = json.loads((path / 'samples.json').read_text(encoding='utf-8')).values()
    assert len(samples) == n
    by_id = {s['doc_id']: s for s in samples}
    assert set(by_id) == set(range(n))
    return [by_id[i] for i in range(n)]


def interval(delta, clusters):
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=delta)
    counts = np.bincount(inv)
    draws = []
    rng = np.random.default_rng(20261201)
    for _ in range(200):
        ids = rng.integers(len(counts), size=(100, len(counts)))
        draws.extend(100 * sums[ids].sum(1) / counts[ids].sum(1))
    return np.percentile(draws, [2.5, 97.5]).tolist()


def stability(samples):
    words = [s['filtered_resps'][0].casefold().split() for s in samples]
    def repeats(ws):
        grams = list(zip(ws, ws[1:], ws[2:], ws[3:]))
        return len(set(grams)) < len(grams)
    return dict(mean_words=float(np.mean([len(w) for w in words])),
                median_words=float(np.median([len(w) for w in words])),
                blank=sum(not w for w in words), above_30_words=sum(len(w)>30 for w in words),
                repeated_four_word_sequence=sum(map(repeats, words)))


def audit(root, task):
    control, equal, n = PAIR[task]
    a, b = [load(root / dirname, n) for dirname in (control, equal)]
    assert all(x['doc'] == y['doc'] and x['target'] == y['target']
               and x['arguments'] == y['arguments'] for x,y in zip(a,b))
    def scores(samples):
        return np.array([s['exact_match'] if task=='text' else s['ocrbench_accuracy']['score']
                         for s in samples], dtype=float)
    sa, sb = scores(a), scores(b)
    delta = sb - sa
    result = dict(n=n, default_score=100*sa.mean(), equal_score=100*sb.mean(),
                  delta_pp=100*delta.mean(), better=int(sum(delta>0)), worse=int(sum(delta<0)),
                  equal=int(sum(delta==0)), question_paired_ci95_pp=interval(delta, np.arange(n)),
                  bootstrap_draws=20000, bootstrap_seed=20261201,
                  default_generation=stability(a), equal_generation=stability(b))
    if task=='text':
        ids=[s['doc']['flickr_original_url'] for s in a]
        assert all(ids)
        result.update(image_clusters=len(set(ids)), image_paired_ci95_pp=interval(delta, ids))
    result['failures'] = [len((root/k/'failures.jsonl').read_text(encoding='utf-8').splitlines()) for k in (control,equal)]
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('task', choices=PAIR)
    parser.add_argument('output', type=Path)
    args=parser.parse_args()
    result=audit(args.results,args.task)
    tmp=args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    tmp.replace(args.output)
