from pathlib import Path
import json,math
root=Path(__file__).resolve().parent
def read(c,a):
 return {(x['id'],x['side']):x for x in map(json.loads,(root/f'trace-{c}-{a}/rows.jsonl').read_text(encoding='utf8').splitlines())}
out=[]
for c in ['real','real_next']:
 for a in ['mas','mas2','split']:
  t=read(c,'splitbf' if a=='split' else 'bf');q=read(c,a);r=[]
  for k,b in t.items():
   if not b['accepted'] or b['free']['ids']!=b['yes']['ids']:continue
   y=q[k];assert b['source']==y['source']
   def score(v):return v['yes']['logp'][:-1]+[v['yes']['stop_lp']]
   diff=[max(0,u-v) for u,v in zip(score(b),score(y))]
   r.append((k,not y['accepted'],sum(diff)/len(diff),max(diff),max(diff[:-1]),diff[-1]))
  n=len(r)//4
  hits=[sum(x[1] for x in sorted(r,key=lambda x:(-x[i],x[0]))[:n]) for i in range(2,6)]
  out.append([c,a,len(r),n,sum(x[1] for x in r),*hits])
print(out)
(root/'loss_probe.json').write_text(json.dumps(out,indent=2))
