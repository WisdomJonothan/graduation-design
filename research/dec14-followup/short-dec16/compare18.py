from pathlib import Path
import json,time,sys
from statistics import mean
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def watch():
 combined=read(Path('rank6-report.json'))['full']['groups']
 baselines=read(Path('six17-report.json'))['groups']
 out={}
 for g,(dynamic,both,_) in combined.items():
  w=Path(f'only18-{g}-author')
  b=Path('only18-inputs')/(g+'-author')/'out'
  if not (w/'diagnostic-summary.json').exists():continue
  r=read(w/'diagnostic-summary.json')
  assert r['baseline_first_mismatches']==r['actual_first_mismatches']==0
  acts=sorted(read(w/'decisions.json'),key=lambda x:x['doc_id'])
  before,after=[rows(d/'token_trace.jsonl') for d in [b,w]]
  assert len(acts)==len(before)==len(after)==1000
  assert all(a['swap'] or x['output_ids']==y['output_ids'] for a,x,y in zip(acts,before,after))
  assert abs(r['base']-baselines[g]['all']['base'])<1e-6
  out[g]=dict(base=r['base'],dynamic=dynamic,rank=r['new'],both=both,extra=both-dynamic-r['new']+r['base'])
 report={'groups':out}
 if out:report['mean']={k:mean(v[k] for v in out.values()) for k in next(iter(out.values()))}
 ocr={}
 for m in ['ocrbase','ocrrank','ocrscale','ocrboth']:
  d=Path(f'{m}-draw1-seed3-author')
  if not (d/'diagnostic-summary.json').exists():continue
  trace={r['doc_id']:r['inputs'] for r in rows(d/'input_tensor_trace.jsonl')}
  assert len(trace)==1000
  if ocr:assert trace==ref
  else:ref=trace
  ocr[m]=read(d/'diagnostic-summary.json')
 report['ocrbench']=ocr
 tmp=Path('compare18.tmp')
 tmp.write_text(json.dumps(report,indent=2));tmp.replace('compare18.json')
 print(len(out),len(ocr),flush=True)
 return len(out)+len(ocr)
for i in range(720):
 if watch()==10 or '--watch' not in sys.argv:break
 time.sleep(120)
