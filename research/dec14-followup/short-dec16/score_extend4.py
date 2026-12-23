import json,sys,time
from pathlib import Path
from statistics import mean
def read(p):return json.loads(p.read_text())
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
def load(d,n,changed=False):
 scores=lines(d/'per_question_scores.jsonl')
 tr=lines(d/'input_tensor_trace.jsonl')
 assert len(tr)==len(scores)==n and not (d/'failures.jsonl').read_text().strip()
 assert all(a['question_id']==b['question_id'] and a['original_doc_id']==b['original_doc_id'] for a,b in zip(scores,tr))
 if changed:assert read(d/'coverage.json')['counts']==[n]*252
 return scores,tr
groups=['draw1-seed3','draw2-seed4','draw1-seed4']
def folders(g,a):
 return [Path('../experiment-2-screening/'+g+'-'+a),Path('../experiment-2-'+g+'-full/'+a)]
def join(g,a,changed=False):
 scores=[];inputs=[];img=[]
 for i,d in enumerate(folders(g,a)):
  p=read(d/'plan.json')
  dst=Path(('verify4-' if not i else 'extend4-')+g+'-'+a) if changed else d/'out'
  if changed and not (dst/'diagnostic-summary.json').exists():return None
  rows,tr=load(dst,[128,872][i],changed)
  assert [r['question_id'] for r in rows]==p['question_ids']
  scores+=[r['score'] for r in rows]
  img+=list(map(str,p['image_ids']))
  inputs+=tr
 return scores,inputs,img
_,ref,images=join(groups[0],'author')
q=[r['question_id'] for r in ref]
pix=[r['inputs']['pixel_values']['sha256'] for r in ref]
assert len(set(q))==len(images)==1000
prior=set(read(Path('../phase128-draw1-seed3/plan.json'))['question_ids'])|set(q[:128])
seen=[j for j in range(1000) if q[j] in prior]
assert len(seen)==256
oldimages={images[i] for i in seen};oldpixels={pix[i] for i in seen}
fresh=[i for i in range(1000) if q[i] not in prior and images[i] not in oldimages and pix[i] not in oldpixels]
subsets={'all':list(range(1000)),'remaining':list(range(128,1000)),'unseen_images':fresh}
def measure(x):return {k:100*mean(x[i] for i in idx) for k,idx in subsets.items()}
report={'questions':{k:len(v) for k,v in subsets.items()},'fresh_images':len({images[i] for i in fresh}),'groups':{}}
for g in groups:
 r=report['groups'][g]={}
 for a in ['author','mean','bt25']:
  scores,t,im=join(g,a)
  assert ref==t and images==im
  r[a]=measure(scores)
print(report,flush=True)
for _ in range(720):
 for g in groups:
  r=report['groups'][g]
  updated=join(g,'author',True)
  if updated:
   scores,t,im=updated
   assert ref==t and images==im
   r['updated']=measure(scores)
   r['gain']={k:v-r['author'][k] for k,v in r['updated'].items()}
 tmp=Path('scores_extend4.tmp')
 tmp.write_text(json.dumps(report,indent=2))
 tmp.replace('scores_extend4.json')
 if '--watch' not in sys.argv or all('updated' in v for v in report['groups'].values()):break
 time.sleep(90)
