import json,sys
from pathlib import Path
group=sys.argv[1]
result={}
for task,n in [('ocr',1000),('doc',226)]:
 prefix='retry' if task=='ocr' and group=='draw1-seed3' else task
 def read(arm):
  d=Path(prefix+arm+'-'+group+'-author')
  t=[json.loads(l) for l in (d/('combined_tokens.jsonl' if prefix=='retry' else 'token_trace.jsonl')).read_text().splitlines()]
  ids={x['doc_id']:x['output_ids'] for x in t}
  s=json.loads((d/'verified-scores.json').read_text())
  assert len(t)==len(s)==n and set(ids)==set(range(n))
  return ids,s
 result[task]={}
 for a,b in [('base','rank'),('scale','both'),('base','scale'),('base','both')]:
  x,u=read(a);y,v=read(b)
  result[task][a+'_'+b]=dict(first_changed=sum(x[i][:1]!=y[i][:1] for i in x),changed=sum(x[i]!=y[i] for i in x),better=sum(i<j for i,j in zip(u,v)),worse=sum(i>j for i,j in zip(u,v)),gain=sum(j-i for i,j in zip(u,v))*(1 if task=='ocr' else 100/n))
print(json.dumps(result,indent=2))
