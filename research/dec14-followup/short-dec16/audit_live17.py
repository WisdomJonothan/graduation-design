from pathlib import Path
import json
def rows(p,f):
 return list(map(json.loads,(p/(f+'.jsonl')).read_text().splitlines()))
report={}
for mode in ['last17','repeat17','scale17b','prev17']:
 for g in ('draw1-seed3','draw2-seed4'):
  for a,c in [('mean','MM'),('bt25','BB'),('author','AA')]:
   d=Path(f'{mode}-{g}-{a}')
   if not (d/'diagnostic-summary.json').exists():continue
   b=Path('../phase128-'+g)/'out-v1'/c if mode in ('last17','scale17b') else Path('../experiment-2-screening')/(g+'-'+a)/'out'
   u,v=[rows(p,'per_question_scores') for p in (b,d)]
   r,s=[rows(p,'token_trace') for p in (b,d)]
   assert len(u)==len(v)==len(r)==len(s)==128
   assert all(x['doc_id']==y['doc_id']==t['doc_id']==w['doc_id']==i and x['question_id']==y['question_id'] and t['input_ids']==w['input_ids'] for i,(x,y,t,w) in enumerate(zip(u,v,r,s)))
   delta=[y['score']-x['score'] for x,y in zip(u,v)]
   change=[i for i,(t,w) in enumerate(zip(r,s)) if t['output_ids'][0]!=w['output_ids'][0]]
   report[str(d)]={'first_changed':len(change),'first_changed_gain':round(100*sum(delta[i] for i in change)/128,4),'overall_gain':round(100*sum(delta)/128,4),'better_ids':[x['question_id'] for x,e in zip(u,delta) if e>0],'worse_ids':[x['question_id'] for x,e in zip(u,delta) if e<0]}
   print(d,list(report[str(d)].values())[:3])
Path('analysis17-live.json').write_text(json.dumps(report,indent=2))
