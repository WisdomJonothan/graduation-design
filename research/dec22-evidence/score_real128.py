"""CPU-only secondary score. Reuse the exact TextVQA scorer of textvqa_by_manifest.py."""
from pathlib import Path as P
import os,json
import pyarrow.parquet as pq
from statistics import mean
from lmms_eval.tasks.textvqa.utils import textvqa_process_results
from review_next import load,orig
root=P('/homeC/wujiaheng/masquant-repro')
pairs=load('real/dev.json')
qs={n for r in pairs for n in r['qids']}
assert len(pairs)==64 and len(qs)==128
records={}
for f in sorted((root/'data/textvqa-val').glob('validation-*.parquet')):
    for batch in pq.ParquetFile(f).iter_batches(batch_size=256,columns=['question_id','question','image_id','answers']):
        for row in batch.to_pylist():
            n=row['question_id']
            if n in qs:
                assert n not in records and len(row['answers'])==10
                records[n]=row
assert records.keys()==qs and len({a['image_id'] for a in records.values()})==128
def norm(s):return ' '.join(s.lower().split())
def summarize(a):
    return round(mean(a)*100,4)
all_rows={};scores={};details={}
for k in ['bf','mas','splitbf','split']:
    arm=orig('real',k); assert len(arm)==64
    values={}
    for r in pairs:
        m=arm[r['id']]
        assert m['inputs']==r['inputs']
        for index,s in enumerate('ab'):
            q=r['qids'][index];doc=records[q]
            assert norm(doc['question'])==r['question']
            pred=m['pred_'+s]
            # Scorer normalizes answers in place. Give each call an independent list.
            v=textvqa_process_results(dict(answers=list(doc['answers']),question_id=q),[pred])
            values[q]=dict(pred=pred,norm=v['submission']['answer'],strict=m['ok_'+s],score=v['exact_match'])
    all_rows[k]=values
    scores[k]=summarize([z['score'] for z in values.values()])
for ref,k in [('bf','mas'),('splitbf','split')]:
    f=all_rows[ref];m=all_rows[k]
    lost=[q for q in f if f[q]['strict'] and not m[q]['strict']]
    extended=[q for q in lost if norm(m[q]['pred']).startswith(norm(f[q]['pred']))]
    def group(ids):
        return dict(n=len(ids),lower=sum(m[q]['score']<f[q]['score'] for q in ids),
                    unchanged=sum(m[q]['score']==f[q]['score'] for q in ids),
                    higher=sum(m[q]['score']>f[q]['score'] for q in ids),
                    points_of_128=round(100*sum(m[q]['score']-f[q]['score'] for q in ids)/128,4))
    details[k]=dict(overall=group(f),new_strict_errors=group(lost),extended=group(extended),extra_qids=extended)
print(scores,details,flush=True)
tmp=P('real128_score.tmp')
tmp.write_text(json.dumps(dict(n=128,scores=scores,details=details,answers=all_rows),allow_nan=False,indent=2))
tmp.replace('real128_score.json')

