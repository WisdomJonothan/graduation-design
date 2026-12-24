from pathlib import Path as P
import json,statistics
root=P('/homeB/wujiaheng')
x=json.load(open('/homeC/wujiaheng/masquant-repro/results/author-textvqa-bf16-full/samples.json'))['textvqa_val']
s={'bf':{r['doc']['question_id']:r['exact_match'] for r in x}}
for m,d in [('author','author-loss-modal-full-20261204/attempts'),('mean','normalized-modal-full-20261204/attempts'),('bt25','bt25-full-20261209/attempts'),('split','splitq-all4-full-20261203')]:
 v={}
 for p in sorted((root/('masquant-'+d)).glob('textvqa-*.try001/results/per_question_scores.jsonl')):
  for r in map(json.loads,p.read_text().splitlines()):
   q=r['question_id'];assert q not in v and x[r['original_doc_id']]['doc']['question_id']==q
   v[q]=r['score']
 s[m]=v
 print(m,len(v))
ids=set.intersection(*(set(v) for v in s.values()))
f=set(json.load(open('../../experiment-2-frozen1000.json'))['question_ids'])
out={}
for label,g in [('matched',ids),('dev',ids&f),('other',ids-f)]:
 b=s['bt25']
 out[label]={m:[len(g),round(100*statistics.mean(v[i] for i in g),4),round(100*statistics.mean(v[i]-b[i] for i in g),4),sum(v[i]>b[i] for i in g),sum(v[i]<b[i] for i in g)] for m,v in s.items()}
print(out)
P('unified23.json').write_text(json.dumps(out,indent=2))
