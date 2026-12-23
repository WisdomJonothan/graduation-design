import numpy as np,json
from pathlib import Path
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
root=Path('..')
plan=read(root/'experiment-2-frozen1000.json')
q=plan['question_ids']
img=plan['image_ids']
keep=set(map(str,read(root/'clean-membership.json')['repeat_retained']))
def paths(g,a):
 if a=='new':
  if Path('six-inputs',g).exists():return [(Path('six17-'+g+'-author'),None)]
  return [(Path(p+'-'+g+'-author'),None) for p in ['verify4','extend4']]
 if g=='draw1-seed2':
  name={'author':'author-loss-modal-full-20261204','mean':'normalized-modal-full-20261204','bt25':'bt25-full-20261209'}[a]
  return [(Path('/homeB/wujiaheng/masquant-'+name)/f'attempts/textvqa-{i}.try001/results',None) for i in range(10)]
 if g in ['draw2-seed2','draw2-seed3']:
  old='seed2-matched-20261212/textvqa-1000/out-' if g.endswith('2') else 'textvqa-seed3-1000/out-v2-'
  return [(Path('../../'+old+a+'-high'),keep),(root/'experiment-2-draw2-extension'/g.split('-')[1]/('out-'+a+'-high'),None)]
 return [(root/'experiment-2-screening'/(g+'-'+a)/'out',None),(root/('experiment-2-'+g+'-full')/a/'out',None)]
groups=read(Path('six17-report.json'))['groups']
def values(g,a):
 d={}
 for p,eligible in paths(g,a):
  for r in rows(p/'per_question_scores.jsonl'):
   i=int(r['question_id'])
   if i not in ids or (eligible is not None and str(i) not in eligible):continue
   assert i not in d
   d[i]=r['score']
 return np.array([d[i] for i in q])
ids=set(q)
s={a:np.stack([values(g,a) for g in groups]) for a in ('author','mean','bt25','new')}
unique,labels=np.unique(img,return_inverse=True)
n=np.bincount(labels)
report={}
for arm in ('author','mean','bt25'):
 rng=np.random.default_rng(1712)
 delta=100*(s['new']-s[arm])
 per=delta.mean(0)
 z=np.bincount(labels,weights=per)
 boot=[]
 for _ in range(100):
  k=rng.integers(0,len(n),(100,len(n)))
  boot.extend(z[k].sum(1)/n[k].sum(1))
 report[arm]=dict(base=100*s[arm].mean(),new=100*s['new'].mean(),delta=delta.mean(),positive_groups=int((delta.mean(1)>0).sum()),interval=np.quantile(boot,[.025,.975]).tolist(),better=int((per>1.e-6).sum()),worse=int((per< -1.e-6).sum()))
print(report)
Path('six17-compare.json').write_text(json.dumps(report,indent=2))
