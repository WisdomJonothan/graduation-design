from pathlib import Path as P
import json,sys,time
from statistics import mean
def read(p):return json.loads(p.read_text())
def table(t,g):
 n,key,f=(226,'docvqa_val',100) if t=='doc' else (1000,'ocrbench',1000)
 ref=None;vals={};info={};out={}
 for m in ('base','rank','both','scale','gate'):
  p=P(t+m+'-'+g+'-author')
  if not (p/'diagnostic-summary.json').exists():continue
  assert not (p/'failures.jsonl').read_text().strip()
  inp=sorted(map(json.loads,(p/'input_tensor_trace.jsonl').read_text().splitlines()),key=lambda x:x['doc_id'])
  assert [x['doc_id'] for x in inp]==list(range(n))
  if ref is not None:assert inp==ref
  ref=inp
  rows=sorted(read(p/'samples.json')[key],key=lambda x:x['doc_id'])
  assert [x['doc_id'] for x in rows]==list(range(n))
  v=[x['anls'] if t=='doc' else x['ocrbench_accuracy']['score'] for x in rows]
  gold=read(p/'summary.json')['results'][key]['anls,none' if t=='doc' else 'ocrbench_accuracy,none']
  assert abs(mean(v)-gold)<1e-8
  vals[m]=v;out[m]=dict(score=mean(v)*f)
  for b in ('base','rank','both'):
   if b in vals and m!=b:
    diff=[a-z for a,z in zip(v,vals[b])]
    out[m][b]=dict(gain=f*mean(diff),better=sum(x>0 for x in diff),worse=sum(x<0 for x in diff))
  if (p/'error21.json').exists():
   rec=read(p/'error21.json');assert rec['gate']==(m=='gate')
   data=rec['per_question'];assert len(data)==n
   ratios=[1-y/x for x,y,_,_ in data if x>0]
   assert len(ratios)==n
   out[m]['mean_local_reduction']=mean(ratios)
   out[m]['changed_groups']=mean(a[-1] for a in data)
   if 'rank' in vals and m in ('both','gate'):
    for tag,high in [('low',False),('high',True)]:
     idx=[i for i,r in enumerate(ratios) if (r>0.1)==high]
     out[m][tag]=dict(n=len(idx),gain_per_100=100*mean(v[i]-vals['rank'][i] for i in idx) if idx else None)
 return out
for _ in range(2880):
 r={t+'-'+g:table(t,g) for t in ('doc','ocr') for g in ('draw1-seed2','draw2-seed2')}
 p=P('errorreport21.tmp');p.write_text(json.dumps(r,indent=2));p.replace('errorreport21.json')
 if '--watch' not in sys.argv or all(len(x)==5 for x in r.values()):break
 time.sleep(120)
