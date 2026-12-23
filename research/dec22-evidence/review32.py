"""Check input counts, summarize the 20 original plus 12 follow-up jobs."""
from pathlib import Path as P
from statistics import mean
import json
from decimal import Decimal as D,ROUND_HALF_UP
root=P(__file__).resolve().parent
prev=root.parent/'dec14-followup/short-dec16'
old=json.loads((prev/'errorreport21.json').read_text())
new=json.loads((prev/'summary22.json').read_text())
assert len(old)==4 and all(set(v)=={'base','rank','scale','both','gate'} for v in old.values())
assert len(new)==12
result={}
for task,n in [('text',6),('doc',6),('ocr',4)]:
 vals={a.split('-',1)[1]:[v[k] for k in ['baseline','fixed','gated']] for a,v in new.items() if a.startswith(task)}
 for a,v in old.items():
  if a.startswith(task):
   g=a.split('-',1)[1]
   assert g not in vals
   vals[g]=[v[k]['score'] for k in ['base','both','gate']]
 assert len(vals)==n
 x,y,z=map(mean,zip(*vals.values()))
 result[task]=dict(groups=vals,base=x,fixed=y,adaptive=z,over_base=z-x,over_fixed=z-y,beat_fixed=sum(c>b for a,b,c in vals.values()))
 print(task,[D(str(i)).quantize(D('.01'),rounding=ROUND_HALF_UP) for i in [x,y,z,z-x,z-y]])
(root/'review32.json').write_text(json.dumps(result,indent=2))
