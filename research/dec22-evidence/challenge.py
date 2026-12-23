from pathlib import Path as P
import os,json,time,datetime,fcntl,math
from statistics import mean
os.chdir(P(__file__).resolve().parent)
guard=open('challenge.lock','a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):return json.loads(P(p).read_text())
def save(name,v):
 t=P(name+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(name)
rows=read('small/dev.json')
assert len(rows)==64
for a,b in zip(rows,read('cache/dev.json')):
 assert a['id']==b['id'] and a['ids']==b['ids'] and a['inputs']!=b['inputs']
def get(k):
 d=P('small_runs',k)
 if not (d/'done.json').exists():return None
 v=list(map(json.loads,(d/'rows.jsonl').read_text().splitlines()))
 assert len(v)==64 and all(a['id']==b['id'] and a['inputs']==b['inputs'] and math.isfinite(b['D']) for a,b in zip(rows,v))
 return v
for _ in range(6480):
 if P('STOP').exists():break
 if not P('challenge.json').exists() and P('layers.json').exists():
  s=read('status.json')['runs']
  if all(k in s for k in ['mas','split','mas2']):
   jobs=[]
   for k,ref in [('mas','bf'),('split','splitbf')]:
    if s[k]['ref_full']>=52 and s[k]['lost']<8:jobs.extend([ref,k])
   save('challenge.json',jobs)
 if P('challenge.json').exists():
  jobs=read('challenge.json');summary={};pending=[]
  for k in jobs:
   ref={'mas':'bf','split':'splitbf'}.get(k)
   a=get(ref) if ref else None
   if a and sum(x['pair'] for x in a)<52:
    summary[k]='skipped: reference below 52/64';continue
   if P('small_runs',k+'.failed').exists():summary[k]='failed';continue
   b=get(k)
   if not b:
    if ref and P('small_runs',ref+'.failed').exists():summary[k]='skipped: failed reference';continue
    pending.append(k);continue
   d=summary[k]=dict(pairs_correct=sum(x['pair'] for x in b),sign=sum(x['sign'] for x in b),flips=sum(x['flip'] for x in b))
   if a:d.update(lost=sum(x['pair'] and not y['pair'] for x,y in zip(a,b)),gain=sum(y['pair'] and not x['pair'] for x,y in zip(a,b)),error=mean(abs(x['D']-y['D']) for x,y in zip(a,b)))
  save('small_status.json',dict(jobs=jobs,summary=summary,pending=pending))
  if not pending:break
 time.sleep(20)

