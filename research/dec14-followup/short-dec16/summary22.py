import json,time,sys
from pathlib import Path as P
from statistics import mean
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def score(d,m):
 n=226 if m=='docgate' else 1000
 if 'only18-inputs' not in d.parts:assert not (d/'failures.jsonl').read_text().strip()
 if m=='textgate':
  seq=rows(d/'per_question_scores.jsonl');return {x['question_id']:x['score'] for x in seq}
 key='ocrbench' if m=='ocrgate' else 'docvqa_val'
 v={x['doc_id']:x['anls'] if n==226 else x['ocrbench_accuracy']['score'] for x in read(d/'samples.json')[key]}
 assert set(v)==set(range(n))
 return v
def check(m,g):
 suffix='-'+g+'-author';target=P(m+suffix)
 if m=='textgate':
  base=score(P('only18-inputs')/(g+'-author')/'out',m);both={}
  for k in ['hold17','rank6']:
   d=P(k+suffix)
   if (d/'diagnostic-summary.json').exists():
    v=score(d,m);assert not v.keys()&both.keys();both.update(v)
 else:
  p='retry' if m=='ocrgate' and g=='draw1-seed3' else m[:3]
  base,both=[score(P(p+k+suffix),m) for k in ['base','both']]
 assert base.keys()==both.keys() and len(base)==(226 if m=='docgate' else 1000)
 f=1000 if m=='ocrgate' else 100
 r={'baseline':f*mean(base.values()),'fixed':f*mean(both.values())}
 if m=='textgate':
  ref=read(P('compare18.json'))['groups'][g];assert abs(r['baseline']-ref['base'])<1e-6 and abs(r['fixed']-ref['both'])<1e-6
 if (target/'diagnostic-summary.json').exists():
  t=score(target,m);assert t.keys()==base.keys() and read(target/'error21.json')['gate']
  if m!='textgate':
   ref=P(p+'base'+suffix)/('combined_trace.jsonl' if p=='retry' else 'input_tensor_trace.jsonl')
   def trace(path):return {x['doc_id']:x['inputs'] for x in rows(path)}
   assert trace(ref)==trace(target/'input_tensor_trace.jsonl')
  r.update(gated=f*mean(t.values()),vs_base=f*mean(t[q]-base[q] for q in t),vs_fixed=f*mean(t[q]-both[q] for q in t))
 return r
jobs=read(P('jobs22.json'))
out={m+'-'+g:check(m,g) for m,g in jobs}
print(out,flush=True)
while True:
 for m,g in jobs:
  k=m+'-'+g
  if 'gated' not in out[k] and P(k+'-author/diagnostic-summary.json').exists():out[k]=check(m,g)
 p=P('summary22.tmp');p.write_text(json.dumps(out,indent=2));p.replace('summary22.json')
 if '--watch' not in sys.argv or all('gated' in x or P(k+'-author.exit22').exists() for k,x in out.items()):break
 time.sleep(90)
