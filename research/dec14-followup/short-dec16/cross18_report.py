from pathlib import Path
import json,time,sys
from statistics import mean
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def run():
 result={}
 for task,n,prefix in [('ocrbench',1000,'retry'),('docvqa_val',226,'doc')]:
  arms={};ref=None
  for arm in ('base','scale','rank','both'):
   d=Path(prefix+arm+'-draw1-seed3-author')
   if not (d/'diagnostic-summary.json').is_file():continue
   assert not (d/'failures.jsonl').read_text().strip()
   trace={r['doc_id']:r['inputs'] for r in rows(d/('combined_trace.jsonl' if prefix=='retry' else 'input_tensor_trace.jsonl'))}
   assert len(trace)==n
   if ref is not None:assert trace==ref
   else:ref=trace
   samples=sorted(read(d/'samples.json')[task],key=lambda x:x['doc_id'])
   assert [x['doc_id'] for x in samples]==list(range(n))
   vals=[float(x['ocrbench_accuracy']['score'] if prefix=='retry' else x['anls']) for x in samples]
   gold=read(d/'summary.json')['results'][task]['ocrbench_accuracy,none' if prefix=='retry' else 'anls,none']
   assert abs(mean(vals)-gold)<1e-8
   arms[arm]=vals
   (d/'verified-scores.json').write_text(json.dumps(vals))
  factor=1000 if prefix=='retry' else 100
  result[task]={}
  for arm,v in arms.items():
   r={'score':mean(v)*factor}
   if 'base' in arms:
    b=arms['base'];r.update(delta=(mean(v)-mean(b))*factor,better=sum(i>j for i,j in zip(v,b)),worse=sum(i<j for i,j in zip(v,b)))
   if prefix=='retry':
    r['categories']={k:sum(x for x,s in zip(v,samples) if s['ocrbench_accuracy']['question_type']==k) for k in sorted(set(s['ocrbench_accuracy']['question_type'] for s in samples))}
   result[task][arm]=r
 t=Path('cross18.tmp');t.write_text(json.dumps(result,indent=2));t.replace('cross18.json')
 print({k:{m:v['score'] for m,v in a.items()} for k,a in result.items()},flush=True)
 return sum(len(a) for a in result.values())
for i in range(720):
 if run()==8 or '--watch' not in sys.argv:break
 time.sleep(60)
