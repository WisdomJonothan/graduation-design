"""Secondary audit, no changes to the original reference answers or scores.

The paired results and individual image transitions are separate units.
Extra words or punctuation are textual observations, not regraded answers.
Only the original 64 natural-image pairs are used. No images or scores
of the held-out synthetic set are read.
"""
from pathlib import Path
from collections import Counter
import json
import re
import math

ROOT = Path(__file__).resolve().parent
arms = ('bf', 'mas', 'splitbf', 'split')
refs = {'mas': 'bf', 'split': 'splitbf'}


def norm(s):
    return ' '.join(s.lower().split())


def words(s):
    return re.findall(r'\w+', norm(s))


def label(s, correct, opposite):
    """Return exclusive answer shapes. Do not reinterpret correctness."""
    t = norm(s)
    if t in correct:
        return 'accepted'
    if not t:
        return 'empty'
    if t in opposite:
        return 'other_image_answer'
    toks = words(t)
    if any(words(a) == toks and toks for a in correct):
        return 'same_word_sequence'
    if any(''.join(words(a)) == ''.join(toks) and toks for a in correct):
        return 'same_characters_after_spacing'
    for a in correct:
        w = words(a)
        if not w:
            continue
        if any(toks[j:j+len(w)] == w for j in range(len(toks)-len(w)+1)):
            return 'reference_plus_extra_words'
    return 'other'


def summary(rows):
    return dict(n=len(rows), shapes=dict(Counter(s['shape'] for s in rows)),
                expected_preferred=sum(s['preferred'] for s in rows),
                qids=[s['qid'] for s in rows])


def main():
    src = json.loads((ROOT/'real/dev.json').read_text(encoding='utf-8'))
    assert len(src) == len({x['id'] for x in src}) == 64
    assert len({q for r in src for q in r['qids']}) == 128
    scores = {}
    for k in arms:
        f = ROOT/'real_runs'/k/'rows.jsonl'
        rows = list(map(json.loads, f.read_text(encoding='utf-8').splitlines()))
        assert len(rows) == 64
        scores[k] = {r['id']: r for r in rows}
        assert set(scores[k]) == {x['id'] for x in src}
        for s in src:
            r = scores[k][s['id']]
            assert r['inputs'] == s['inputs']
            assert r['pair'] == (r['ok_a'] and r['ok_b'])
            assert r['sign'] == (r['d_a'] > 0 > r['d_b'])
            assert math.isclose(r['D'], r['d_a']-r['d_b'])
            for i,side in enumerate('ab'):
                assert r['ok_'+side] == (norm(r['pred_'+side]) in s['accepted'][i])
    out = {'scope':'64 exploratory pairs, 128 distinct TextVQA questions; custom strict matching, not official aggregate scoring',
           'shape_note':'Extra words and punctuation are not necessarily equivalent in meaning. Scores are unchanged.',
           'methods': {}}
    pair_losses, dropped, wrong = {}, {}, {}
    for arm,ref in refs.items():
        losses, gains, pairs_down, pairs_up, errors = [], [], set(), set(), []
        for r in src:
            key = r['id']
            t, q = scores[ref][key], scores[arm][key]
            if t['pair'] and not q['pair']:
                pairs_down.add(key)
            if q['pair'] and not t['pair']:
                pairs_up.add(key)
            for j, side in enumerate('ab'):
                pred = q['pred_'+side]
                prev = t['pred_'+side]
                record = dict(pair=key, side=side, qid=r['qids'][j], question=r['question'],
                              accepted=r['accepted'][j], before=prev, after=pred,
                              shape=label(pred,r['accepted'][j],r['accepted'][1-j]),
                              preferred=q['d_'+side]*(1-2*j)>0, pair_preferred=q['sign'])
                if not q['ok_'+side]:
                    errors.append(record)
                    if t['ok_'+side]:
                        losses.append(record)
                elif not t['ok_'+side]:
                    gains.append(record)
        pair_losses[arm] = pairs_down
        dropped[arm] = {s['qid']:s for s in losses}
        wrong[arm] = {s['qid']:s for s in errors}
        records = [r for r in losses if r['pair'] in pairs_down]
        assert len(pairs_down) == len({x['pair'] for x in records})
        out['methods'][arm] = dict(
            strict_pairs={k:sum(r['pair'] for r in scores[k].values()) for k in (ref, arm)},
            strict_images={k:sum(r['ok_a']+r['ok_b'] for r in scores[k].values()) for k in (ref, arm)},
            lost_pairs=sorted(pairs_down), regained_pairs=sorted(pairs_up),
            lost_images_within_lost_pairs=summary(records),
            losses_all_images=summary(losses), recovered_images=summary(gains),
            all_errors=summary(errors), loss_details=losses, recovery_details=gains)
    out['common_pair_losses'] = sorted(pair_losses['mas'] & pair_losses['split'])
    out['common_image_losses'] = [dict(mas=dropped['mas'][q], split=dropped['split'][q])
                                  for q in sorted(dropped['mas'].keys() & dropped['split'].keys())]
    shared = sorted(wrong['mas'].keys() & wrong['split'].keys())
    out['shared_image_errors'] = shared
    out['shared_errors_already_wrong_in_both_references'] = [q for q in shared if all(q not in dropped[k] for k in refs)]
    # Candidate-pair difficulty as a diagnostic, including out-of-set predictions.
    for k in arms:
        x = list(scores[k].values())
        out.setdefault('pair_breakdown', {})[k] = dict(Counter(
            'prefers_correct_%s__generated_correct_%s' % (r['sign'],r['pair']) for r in x))
    (ROOT/'real_review.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for k, metrics in out['methods'].items():
        print(k,{n:v for n,v in metrics.items() if not n.endswith('details')})
    print('common single-image loss',[e['mas']['qid'] for e in out['common_image_losses']])
    print('common errors',len(shared),'already wrong',len(out['shared_errors_already_wrong_in_both_references']))
    print(out['pair_breakdown'])


if __name__ == '__main__':
    main()
