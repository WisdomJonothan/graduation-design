import json,sys,time,statistics
from pathlib import Path
def load(f):return json.loads(Path(f).read_text())
def rows(f):return list(map(json.loads,Path(f).read_text().splitlines()))
def paired(d):
 a=rows(d/'per_question_scores.jsonl')
 b=rows(d/'input_tensor_trace.jsonl')
 assert len(a)==len(b)
 assert all(x['question_id']==y['question_id'] and x['original_doc_id']==y['original_doc_id'] for x,y in zip(a,b))
 return {x['question_id']:(x['score'],y['inputs']) for x,y in zip(a,b)}
def aggregate():
 plan=load('../experiment-2-frozen1000.json')
 ids=plan['question_ids']
 ref=paired(Path('six-inputs/draw1-seed2/out'))
 assert len(ref)==len(ids)==1000
 seen=set(load('../phase128-draw1-seed3/plan.json')['question_ids'])|set(load('../experiment-2-screening/draw1-seed3-author/plan.json')['question_ids'])
 images=dict(zip(ids,plan['image_ids']))
 pixels={i:ref[i][1]['pixel_values']['sha256'] for i in ids}
 exclude={images[i] for i in seen};xp={pixels[i] for i in seen}
 fresh=[i for i in ids if i not in seen and images[i] not in exclude and pixels[i] not in xp]
 assert len(fresh)==714
 report={}
 for g in load('../experiment-2-six-pair-progress.json')['pairs']:
  w=Path('six-inputs')/g
  if w.exists():
   before=paired(w/'out')
   d=Path('six17-'+g+'-author')
   if not (d/'diagnostic-summary.json').exists():
    assert all(ref[i][1]==before[i][1] for i in ids)
    continue
   after=paired(d)
   assert load(d/'coverage.json')['counts']==[1000]*252
  else:
   before=paired(Path('../experiment-2-screening/'+g+'-author/out'))|paired(Path('../experiment-2-'+g+'-full/author/out'))
   after=paired(Path('verify4-'+g+'-author'))|paired(Path('extend4-'+g+'-author'))
  assert len(before)==len(after)==1000 and all(ref[i][1]==before[i][1]==after[i][1] for i in ids)
  report[g]={}
  for label,ix in [('all',ids),('fresh',fresh)]:
   a,b=[100*statistics.mean(m[i][0] for i in ix) for m in (before,after)]
   report[g][label]=dict(base=a,new=b,delta=b-a)
 avg={label:{k:statistics.mean(item[label][k] for item in report.values()) for k in ('base','new','delta')} for label in ('all','fresh')}
 out=dict(completed=len(report),improved=sum(item['all']['delta']>0 for item in report.values()),average=avg,groups=report)
 tmp=Path('six17-report.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace('six17-report.json')
 print(len(report),avg,flush=True)
 return len(report)
for i in range(720):
 if aggregate()==6 or '--watch' not in sys.argv:break
 time.sleep(120)
