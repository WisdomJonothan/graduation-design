from pathlib import Path
import numpy as np,json,time
groups=['draw1-seed3','draw2-seed4']
def arrays(rows):
 s=np.asarray([r['scores'] for r in rows])
 gap=s[:,:,0]-s[:,:,1]
 assert (gap[:,-1]>=0).all()
 x=np.clip(gap[:,:-1]-gap[:,-1:],-4,4)
 p=np.array([r['probs'][:2] for r in rows])
 return gap[:,-1],x,p
def fit(rows):
 gap,x,p=arrays(rows)
 # Penalize deviations from the final layer, preserve pair order symmetry.
 total=p.sum(1)
 w=total*(gap<=2)
 y=p[:,0]/np.maximum(total,1e-12)
 b=np.zeros(5)
 for _ in range(20):
  pred=1/(1+np.exp(-np.clip(gap+x@b,-40,40)))
  grad=x.T@(w*(pred-y))+4*b
  h=x.T@((w*pred*(1-pred))[:,None]*x)+4*np.eye(5)
  b-=np.linalg.solve(h,grad)
 return b
def evaluate(rows,b):
 gap,x,p=arrays(rows)
 change=(gap<=1)&(gap+x@b<0)
 gold=np.array([r['gold'] for r in rows])
 ids=np.asarray([r['ids'] for r in rows])
 base=gold==ids[:,0]
 new=gold==ids[np.arange(len(rows)),change.astype(int)]
 return {k:int(v) for k,v in dict(n=len(rows),base=base.sum(),reranked=new.sum(),close=(gap<=1).sum(),swaps=change.sum(),fixed=(new&~base).sum(),lost=(base&~new).sum(),top2=(ids[:,:2]==gold[:,None]).any(1).sum()).items()}
if __name__=='__main__':
 data={}
 for g in groups:
  d=Path('rank17-'+g+'-author')
  for _ in range(360):
   if (d/'diagnostic-summary.json').exists():break
   time.sleep(15)
  data[g]=list(map(json.loads,(d/'features.jsonl').read_text().splitlines()))
  assert [r['index'] for r in data[g]]==list(range(128))
 report={}
 for i,g in enumerate(groups):
  b=fit(data[groups[1-i]])
  report[g]=dict(coeff=b.tolist(),test=evaluate(data[g],b))
 b=fit(sum(data.values(),[]))
 report['pooled']=b.tolist()
 print(report,flush=True)
 path=Path('rank17-fit.tmp');path.write_text(json.dumps(report,indent=2));path.replace('rank17-fit.json')
