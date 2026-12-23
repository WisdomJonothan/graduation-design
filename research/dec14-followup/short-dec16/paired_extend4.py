from score_extend4 import groups,join,subsets,images,q
import numpy as np,json
from pathlib import Path
rng=np.random.default_rng(1712)
def data(g,m):
 a,t,im=join(g,'author' if m=='updated' else m,m=='updated')
 assert im==images and [r['question_id'] for r in t]==q
 return a
scores={m:np.array([data(g,m) for g in groups]) for m in ['author','mean','bt25','updated']}
stats={}
for k in ['all','unseen_images']:
 ix=np.array(subsets[k])
 ids,labels=np.unique(np.array(images)[ix],return_inverse=True)
 n=np.bincount(labels)
 out={}
 for m in ('author','mean','bt25'):
  d=100*(scores['updated']-scores[m])[:,ix].mean(0)
  z=np.bincount(labels,weights=d)
  parts=[]
  for _ in range(100):
   pick=rng.integers(0,len(n),size=(100,len(n)))
   parts.append(z[pick].sum(1)/n[pick].sum(1))
  out[m]=dict(n=len(ix),images=len(n),delta=d.mean(),interval=np.quantile(np.concatenate(parts),[.025,.975]).tolist(),improved=int((d>1e-7).sum()),worse=int((d< -1e-7).sum()))
 stats[k]=out
print(stats)
Path('paired_extend4.json').write_text(json.dumps(stats,indent=2))
