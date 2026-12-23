import json,time,sys
from pathlib import Path
from statistics import mean
def load(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def run():
 result={}
 for g in ('draw1-seed3','draw1-seed4','draw2-seed4'):
  b=Path('verify4-'+g+'-author')
  for name in ('lite17','fixrank17' if g=='draw2-seed4' else 'rerank17'):
   w=Path(name+'-'+g+'-author')
   if not (w/'diagnostic-summary.json').exists():continue
   base,new=[rows(d/'per_question_scores.jsonl') for d in (b,w)]
   assert len(base)==len(new)==128 and not (w/'failures.jsonl').read_text().strip()
   assert [x['question_id'] for x in base]==[x['question_id'] for x in new]
   assert load(w/'coverage.json')['counts']==[128]*252
   assert rows(w/'input_tensor_trace.jsonl')==rows(b/'input_tensor_trace.jsonl')
   summary=load(w/'diagnostic-summary.json')
   assert abs(summary['new']-100*mean(x['score'] for x in new))<1e-6
   if name!='lite17':
    acts=sorted(load(w/'decisions.json'),key=lambda x:x['doc_id'])
    before,after=[sorted(rows(d/'token_trace.jsonl'),key=lambda r:r['doc_id']) for d in (b,w)]
    assert len(acts)==len(before)==len(after)==128
    summary['changed_without_swap']=sum(t['output_ids']!=u['output_ids'] for t,u,r in zip(before,after,acts) if not r['swap'])
    summary['valid']=not any(summary[k] for k in ('changed_without_swap','actual_first_mismatches','baseline_first_mismatches'))
    if name=='fixrank17':
     prev=rows(Path('rerank17-'+g+'-author/per_question_scores.jsonl'))
     summary['changed_after_fix']=[i for i,(x,y) in enumerate(zip(prev,new)) if x['score']!=y['score']]
   result.setdefault('lite' if name=='lite17' else 'rank',{})[g]=summary
 for tag,data in result.items():
  data['avg']={k:mean(x[k] for x in data.values()) for k in ('base','new')}
  print(tag,len(data)-1,data['avg'],flush=True)
 t=Path('next17.tmp');t.write_text(json.dumps(result,indent=2));t.replace('next17.json')
 return sum(len(d)-1 for d in result.values())
for i in range(360):
 if run()==6 or '--watch' not in sys.argv:break
 time.sleep(45)
