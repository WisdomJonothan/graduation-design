"""Partition errors without modifying the recorded scores or supplying choices at generation time."""
from pathlib import Path as P
from collections import Counter
import json,time,sys,os
from decimal import Decimal,InvalidOperation
os.chdir(P(__file__).resolve().parent)
def norm(s):return ' '.join(s.casefold().split())
def numeric(s):
 try:
  v=Decimal(s.strip())
  if v.is_finite():return v
 except InvalidOperation:pass
 return None
def audit(d,index):
 real=d.parent.name=='real_runs'
 rows=[json.loads(s) for s in (d/'rows.jsonl').read_text().splitlines()]
 assert len(rows)==len(index)==64 and set(x['id'] for x in rows)==index.keys()
 counts=Counter();cases=[]
 for row in rows:
  ref=index[row['id']]
  for j,k in enumerate('ab'):
   x=norm(row['pred_'+k])
   ok=row['ok_'+k]
   alt=ref['ab'[1-j]]
   chosen=(1 if j==0 else -1)*row['d_'+k]
   pref='correct' if chosen>0 else 'opposite' if chosen<0 else 'tie'
   if ok:kind='accepted'
   elif (x in ref['accepted'][1-j] if real else x==norm(alt)):kind='opposite_answer'
   elif not real and ref['task']=='price' and numeric(x) is not None and numeric(x)==numeric(ref[k]):kind='price_format'
   elif not x:kind='empty'
   else:kind='other_answer'
   counts[kind+'__pref_'+pref]+=1
   if not ok:cases.append(dict(id=row['id'],side=k,gold=ref[k],other=alt,prediction=row['pred_'+k],category=kind,preference=pref))
 assert sum(counts.values())==128
 return dict(images=128,errors=len(cases),counts=counts,cases=cases)
def review():
 out={}
 for folder,cache in [('runs','cache'),('small_runs','small'),('real_runs','real')]:
  if not P(cache,'dev.json').exists():continue
  index={x['id']:x for x in json.loads(P(cache,'dev.json').read_text())}
  for p in sorted(P(folder).glob('*/done.json')):
   out[str(p.parent)]=audit(p.parent,index)
 tmp=P('answer_audit.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace('answer_audit.json')
 return out
if os.name=='posix':
 import fcntl
 fd=open('answer_audit.lock','a')
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
for _ in range(2160):
 out=review()
 if not '--watch' in sys.argv:
  print({k:v['counts'] for k,v in out.items()});break
 if P('STOP').exists():break
 if P('status.json').exists() and json.loads(P('status.json').read_text())['complete'] and P('small_status.json').exists() and not json.loads(P('small_status.json').read_text())['pending']:
  review()
  break
 time.sleep(30)

