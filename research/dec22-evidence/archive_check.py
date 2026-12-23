"""Inspect previously scored full runs; no fitting, inference, or edits to scores."""
import json
from pathlib import Path as P
from statistics import mean
from collections import Counter
import pyarrow.parquet as pq
from lmms_eval.tasks.textvqa.utils import textvqa_process_results
home=P('/homeC/wujiaheng/masquant-repro')
root=P('/homeB/wujiaheng')
x=json.loads((home/'results/author-textvqa-bf16-full/samples.json').read_text())['textvqa_val']
docs={r['doc']['question_id']:r['doc'] for r in x}
bf={r['doc']['question_id']:(r['filtered_resps'][0],r['exact_match']) for r in x}
images={}
for f in sorted((home/'data/textvqa-val').glob('validation-*.parquet')):
    for r in pq.read_table(f,columns=['question_id','image_id']).to_pylist():
        q=r['question_id'];assert q not in images
        images[q]=r['image_id']
assert len(images)==len(bf)==len(x)==5000 and images.keys()==bf.keys()
held={images[q] for r in json.loads(P('real/dev.json').read_text()) for q in r['qids']}
assert len(held)==128
def read(p):return [json.loads(s) for s in p.read_text().splitlines()]
def norm(s):return ' '.join(s.lower().split())
def validate(results):
    for q,(ans,score) in results.items():
        row=dict(question_id=q,answers=list(docs[q]['answers']))
        assert abs(textvqa_process_results(row,[ans])['exact_match']-score)<1e-6
def shape(x,y):
    a,b=norm(x),norm(y)
    if a==b:return 'same'
    if a and b.startswith(a):return 'extra_tail'
    if b and a.startswith(b):return 'cut_short'
    if a and a in b:return 'extra_elsewhere'
    return 'other'
def audit(v,ids):
    down=[q for q in ids if v[q][1]<bf[q][1]]
    up=[q for q in ids if v[q][1]>bf[q][1]]
    def summary(qs):
        c=Counter(shape(bf[q][0],v[q][0]) for q in qs)
        extra=[q for q in qs if shape(bf[q][0],v[q][0])=='extra_tail']
        boundary=[q for q in extra if not norm(v[q][0])[len(norm(bf[q][0]))].isalnum()]
        return dict(n=len(qs),shapes=dict(c),word_end_n=len(boundary),
                    word_end_points=round(100*sum(v[q][1]-bf[q][1] for q in boundary)/len(ids),4),extra_tail_points=round(100*sum(v[q][1]-bf[q][1] for q in extra)/len(ids),4))
    return dict(n=len(ids),images=len({images[q] for q in ids}),bf=round(100*mean(bf[q][1] for q in ids),4),
                quant=round(100*mean(v[q][1] for q in ids),4),down=summary(down),up=summary(up),
                lost_full=summary([q for q in down if bf[q][1]==1]))
validate(bf)
out={'note':'Both archival runs compared with the same historical BF16; different runtime settings. Prefix means a nonempty string prefix, not necessarily a complete word. For word_end, the next character is not a letter or digit. No training or independent test.'}
runs={}
for k,d in [('mas','masquant-author-loss-modal-full-20261204/attempts'),('split','masquant-splitq-all4-full-20261203')]:
    v={}
    for p in sorted((root/d).glob('textvqa-*.try001/results/per_question_scores.jsonl')):
        assert not (p.parent/'failures.jsonl').read_text().strip()
        preds=read(p.parent/'predictions.jsonl')
        a={r['doc_id']:r for r in preds}
        rows=read(p)
        assert len(preds)==len(a)==len(rows)
        for r in rows:
            q=r['question_id']
            assert q not in v and x[r['original_doc_id']]['doc']['question_id']==q
            z=a[r['doc_id']]
            assert not z.get('failure') and z.get('original_doc_id',r['original_doc_id'])==r['original_doc_id']
            v[q]=z['prediction'],r['score']
    assert v.keys()==bf.keys()
    validate(v)
    runs[k]=v
    out[k]={'all':audit(v,list(bf)),'other_images':audit(v,[q for q in bf if images[q] not in held])}
    print(k,out[k],flush=True)
def joint(ids):
    losses={};extended={}
    for k,v in runs.items():
        losses[k]={q for q in ids if v[q][1]<bf[q][1]}
        extended[k]={q for q in losses[k] if shape(bf[q][0],v[q][0])=='extra_tail' and not norm(v[q][0])[len(norm(bf[q][0]))].isalnum()}
    shared=losses['mas']&losses['split']
    return dict(both_lost=len(shared),both_extended=len(extended['mas']&extended['split']),
                only_mas_extended_among_shared=len((shared&extended['mas'])-extended['split']),
                only_split_extended_among_shared=len((shared&extended['split'])-extended['mas']))
out['joint']={'all':joint(list(bf)),'other_images':joint([q for q in bf if images[q] not in held])}
print(out['joint'])
P('archive_check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+chr(10))

