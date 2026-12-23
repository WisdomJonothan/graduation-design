import json
from pathlib import Path
root=Path.cwd().parent
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
plan=read(root/'experiment-2-frozen1000.json')
old=Path('/homeB/wujiaheng/masquant-author-loss-modal-full-20261204')
keep=set(map(str,read(root/'clean-membership.json')['repeat_retained']))
for draw,seed in [(2,2),(2,3),(1,2)]:
 g=f'draw{draw}-seed{seed}'
 if draw==1:
  a=read(old/'registered.json')
  a.update(scales_sha256=a['smoothing_sha256'],runtime_work=str(old),fit_dir='fit')
  sources=[(old/f'attempts/textvqa-{i}.try001/results',None) for i in range(10)]
 else:
  w=root/f'experiment-2-draw2-extension/seed{seed}'
  a=read(w/'registered.json')['arms']['author-high']
  prior=root.parent/('seed2-matched-20261212/textvqa-1000/out-author-high' if seed==2 else 'textvqa-seed3-1000/out-v2-author-high')
  sources=[(prior,keep),(w/'out-author-high',None)]
 assert float(a.get('rank',a.get('rank_ratio')))==.2
 assert (Path(a['runtime_work'])/'fit/widths.json').exists()
 d=Path('six-inputs')/g
 out=d/'out'
 out.mkdir(parents=True,exist_ok=True)
 sel=set(plan['question_ids'])
 for f in ('per_question_scores.jsonl','input_tensor_trace.jsonl'):
  data={}
  for src,subset in sources:
   for r in rows(src/f):
    q=int(r['question_id'])
    if q in sel and (subset is None or str(q) in subset):
     assert q not in data
     data[q]=r
  assert len(data)==1000
  result=[]
  for i,(q,doc) in enumerate(zip(plan['question_ids'],plan['original_doc_ids'])):
   r=data[q];assert r['original_doc_id']==doc
   result.append(dict(r,doc_id=i,question_id=q))
  if f.startswith('per'):
   score=sum(r['score'] for r in result)/10
   assert abs(score-read(root/'experiment-2-six-pair-progress.json')['pairs'][g]['scores']['author'])<1e-6
   print(g,score)
  (out/f).write_text(''.join(json.dumps(r)+chr(10) for r in result))
 (d/'plan.json').write_text(json.dumps({k:plan[k] for k in ['question_ids','image_ids','original_doc_ids']}))
 (d/'registered.json').write_text(json.dumps({'arms':{'author':a}}))
