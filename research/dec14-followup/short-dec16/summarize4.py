from pathlib import Path
from statistics import mean
import json,time,sys
def read(p):return json.loads(p.read_text())
def scores(d):
 assert not (d/'failures.jsonl').read_text().strip()
 rows=list(map(json.loads,(d/'per_question_scores.jsonl').read_text().splitlines()))
 assert len(rows)==128 and len({r['question_id'] for r in rows})==128
 val=100*mean(r['score'] for r in rows)
 assert abs(val-100*read(d/'summary.json')['results']['textvqa_val']['exact_match,none'])<1.e-6
 return val,[r['question_id'] for r in rows]
def summarize():
 report={}
 for mode in ('scale17b','verify4'):
  checks={};ids=None
  for f in sorted(Path('.').glob(mode+'-*/diagnostic-summary.json')):
   d=f.parent; _,draw,seed,arm=d.name.split('-')
   g=draw+'-'+seed
   b=Path('../phase128-'+g)/'out-v1'/dict(mean='MM',bt25='BB')[arm] if mode=='scale17b' else Path('../experiment-2-screening')/(g+'-'+arm)/'out'
   old,q=scores(b);new,r=scores(d)
   assert q==r and (ids is None or q==ids)
   ids=q
   info=read(d/'coverage.json')
   assert info['counts']==[128]*252
   e0,e1,_=info['errors']
   assert 0<=e1<=e0
   checks[g+'-'+arm]=dict(base=old,new=new,delta=new-old,error_drop_pct=100*(1-e1/e0))
  agg={}
  for arm in ['bt25','mean','author','all']:
   subset=[v for k,v in checks.items() if arm=='all' or k.endswith('-'+arm)]
   if subset:agg[arm]=dict(n=len(subset),**{k:mean(v[k] for v in subset) for k in ('base','new','delta')})
  report[mode]=dict(groups=checks,averages=agg)
 temp=Path('verified4.tmp')
 temp.write_text(json.dumps(report,indent=2))
 temp.replace('verified4.json')
 print(report['verify4']['averages'],flush=True)
 return len(report['verify4']['groups'])
for i in range(720):
 if summarize()==9 or '--watch' not in sys.argv:break
 time.sleep(60)
