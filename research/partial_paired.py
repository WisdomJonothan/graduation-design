"""Paired comparison over whatever textvqa/ocrbench parts are complete in two work dirs.

Reads attempts/<part>.try*/results/per_question_scores.jsonl from both arms,
joins on original_doc_id, and reports per-dataset accuracy plus the paired
cluster-bootstrap gain.

Usage: partial_paired.py --base DIR --treat DIR [--parts textvqa-0 textvqa-1 ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/homeB/wujiaheng/masquant-normalized-modal-low-full-20261204')
from audit_low_budget_full import paired  # noqa: E402


def image_keys(results):
    """doc_id -> image key, taken from samples.json when available."""
    keys = {}
    path = results / 'samples.json'
    if not path.exists():
        return keys
    samples = json.loads(path.read_text())
    items = samples if isinstance(samples, list) else samples.get('samples', samples.get('rows', []))
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        key = item.get('image') or item.get('flickr_300k_url') or item.get('image_id') or index
        doc_id = item.get('doc_id', item.get('index', index))
        keys[str(doc_id)] = str(key)
    return keys


def rows(work, part):
    out = {}
    for attempt in sorted((work / 'attempts').glob(part + '.try*')):
        results = attempt / 'results'
        scores = results / 'per_question_scores.jsonl'
        if not scores.exists():
            continue
        keys = image_keys(results)
        for line in scores.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                row['cluster'] = keys.get(str(row['doc_id']), str(row['original_doc_id']))
                out[row['original_doc_id']] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--treat', type=Path, required=True)
    ap.add_argument('--parts', nargs='+', default=None)
    a = ap.parse_args()
    base, treat = a.base.resolve(), a.treat.resolve()
    if a.parts:
        parts = a.parts
    else:
        done = {p.name.split('.try')[0] for p in (base / 'attempts').glob('*.try*')
                if (p / 'results' / 'done.json').exists()}
        parts = [p for p in sorted(done)
                 if (treat / 'attempts' / (p + '.try001') / 'results' / 'done.json').exists()]
    if not parts:
        raise SystemExit('no parts complete in both arms')
    summary = {}
    for dataset in ('textvqa', 'ocrbench'):
        sel = [p for p in parts if p.startswith(dataset)]
        if not sel:
            continue
        b, t, labels, ids = [], [], [], []
        for part in sel:
            br, tr = rows(base, part), rows(treat, part)
            common = sorted(set(br) & set(tr))
            for qid in common:
                b.append(br[qid]['score'])
                t.append(tr[qid]['score'])
                labels.append(br[qid].get('cluster', str(qid)))
                ids.append(qid)
        b, t = np.asarray(b, float), np.asarray(t, float)
        stats = paired(t, b, np.asarray(labels, dtype=object))
        summary[dataset] = {'parts': sel, 'questions': len(b),
                            'base_percent': float(b.mean() * 100),
                            'treat_percent': float(t.mean() * 100),
                            'delta_pp': float((t - b).mean() * 100),
                            'ci95': [float(x) for x in stats['paired_cluster_bootstrap95_pp']]}
        print(f'{dataset:9s} n={len(b):5d} base {b.mean()*100:6.3f}  treat {t.mean()*100:6.3f}  '
              f'delta {(t-b).mean()*100:+6.3f}  CI95 [{stats["paired_cluster_bootstrap95_pp"][0]:+.3f},'
              f'{stats["paired_cluster_bootstrap95_pp"][1]:+.3f}]  parts={len(sel)}')
    (base / 'partial-paired.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
