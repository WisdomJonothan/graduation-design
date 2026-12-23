import json,time,sys
from pathlib import Path
from statistics import mean
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def run():
 report={}
 for g in ['draw1-seed3','draw1-seed4','draw2-seed4']:
  w=Path('rerank17-'+g+'-author')
  if not (w/'diagnostic-summary.json').exists():continue
  b=Path('verify4-'+g+'-author')
  def ordered(path):
   data=sorted(rows(path),key=lambda r:r['doc_id'])
   assert [r['doc_id'] for r in data]==list(range(128))
   return data
  base,new=[ordered(d/'per_question_scores.jsonl') for d in [b,w]]
  before,after=[ordered(d/'token_trace.jsonl') for d in [b,w]]
  acts=sorted(json.loads((w/'decisions.json').read_text()),key=lambda r:r['doc_id'])
  assert len(acts)==128
  summary=json.loads((w/'diagnostic-summary.json').read_text())
  assert json.loads((w/'coverage.json').read_text())['counts']==[128]*252
  for i,(x,y,row,old,cur) in enumerate(zip(base,new,acts,before,after)):
   assert x['question_id']==y['question_id'] and row['doc_id']==i and old['input_ids']==cur['input_ids']
   assert not row['swap'] or row['margin']<=1
  same=[i for i,r in enumerate(acts) if not r['swap']]
  summary['changed_without_swap']=sum(before[i]['output_ids']!=after[i]['output_ids'] for i in same)
  summary['swap_gain']=100*sum(y['score']-x['score'] for x,y,r in zip(base,new,acts) if r['swap'])/128
  summary['close']=sum(r['margin']<=1 for r in acts)
  summary['valid']=not any(summary[k] for k in ('changed_without_swap','actual_first_mismatches','baseline_first_mismatches'))
  report[g]=summary
 out={'groups':report}
 if report:
  out['mean_delta']=mean(v['new']-v['base'] for v in report.values())
  out['all_valid']=all(v['valid'] for v in report.values())
 tmp=Path('rank17-report.tmp')
 tmp.write_text(json.dumps(out,indent=2));tmp.replace('rank17-report.json')
 print(out,flush=True)
 return len(report)
for i in range(480):
 if run()==3 or '--watch' not in sys.argv:break
 time.sleep(90)
