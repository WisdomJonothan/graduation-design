import json,time,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
tok=Tokenizer.from_file('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct/tokenizer.json')
plan=read(Path('../experiment-2-frozen1000.json'))
ids=plan['question_ids']
images=dict(zip(ids,plan['image_ids']))
fresh=read(Path('hold-inputs/draw1-seed3-author/plan.json'))['question_ids']
assert len(set(fresh))==714
groups=read(Path('six17-report.json'))['groups']
def audit(g,prefix):
 w=Path(prefix+'-'+g+'-author')
 b=Path(('hold' if prefix=='hold17' else 'rank6')+'-inputs')/(g+'-author')/'out'
 if not (w/'diagnostic-summary.json').exists():return {}
 assert not (w/'failures.jsonl').read_text().strip()
 assert rows(b/'input_tensor_trace.jsonl')==rows(w/'input_tensor_trace.jsonl')
 acts=sorted(read(w/'decisions.json'),key=lambda x:x['doc_id'])
 parts=[rows(d/f) for f in ('token_trace.jsonl','per_question_scores.jsonl') for d in [b,w]]
 n=len(acts)
 assert read(w/'coverage.json')['counts']==[n]*252 and all(len(r)==n for r in parts)
 out={}
 for j,(r,t,u,x,y) in enumerate(zip(acts,*parts)):
  assert all(z['doc_id']==j for z in (r,t,u,x,y)) and t['input_ids']==u['input_ids']
  assert x['question_id']==y['question_id'] and r['post_penalty_top']==t['output_ids'][0]
  if r['swap']:assert u['output_ids'][0]==r['ids'][1]
  else:assert t['output_ids']==u['output_ids'] and x['score']==y['score']
  a,c=[tok.decode([i]).strip().casefold() for i in r['ids']]
  skip=a.startswith(c) or c.startswith(a) or chr(65533) in a+c
  out[x['question_id']]=[x['score'],y['score'],x['score'] if skip else y['score']]
 assert len(out)==n
 return out
def summary(data,subset):
 valid=[g for g in groups if set(subset)<=data[g].keys()]
 if not valid:return {}
 ar=np.array([[data[g][q] for q in subset] for g in valid])*100
 diff=(ar[:,:,1]-ar[:,:,0]).mean(0)
 labels=np.unique([images[i] for i in subset],return_inverse=True)[1]
 counts=np.bincount(labels);sums=np.bincount(labels,weights=diff)
 rng=np.random.default_rng(1712);boot=[]
 for _ in range(100):
  sample=rng.integers(0,len(counts),(100,len(counts)))
  boot.extend(sums[sample].sum(1)/counts[sample].sum(1))
 return dict(groups={g:v.tolist() for g,v in zip(valid,ar.mean(1))},average=ar.mean((0,1)).tolist(),gain=float(diff.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),n=len(subset),higher=int((diff>1e-6).sum()),lower=int((diff< -1e-6).sum()))
data={g:audit(g,'hold17') for g in groups}
done=set()
for _ in range(720):
 update=False
 for g in groups:
  if g in done:continue
  add=audit(g,'rank6')
  if not add:continue
  assert not data[g].keys()&add.keys()
  data[g].update(add)
  assert set(data[g])==set(ids)
  assert abs(np.mean([data[g][i][0] for i in ids])*100-groups[g]['all']['new'])<1e-6
  done.add(g);update=True
 if update or _==0:
  report=dict(columns=['dynamic','reranked','skip_prefix'],fresh=summary(data,fresh),full=summary(data,ids))
  tmp=Path('rank6.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace('rank6-report.json')
  print(report,flush=True)
 if len(done)==6 or '--watch' not in sys.argv:break
 time.sleep(90)
