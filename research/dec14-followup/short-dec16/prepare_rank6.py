from pathlib import Path
import json
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
plan=read(Path('../experiment-2-frozen1000.json'))
fresh=set(read(Path('hold-inputs/draw1-seed3-author/plan.json'))['question_ids'])
assert len(fresh)==714
for g in ('draw1-seed2','draw2-seed2','draw2-seed3','draw1-seed3','draw1-seed4','draw2-seed4'):
 d=Path('rank6-inputs')/(g+'-author')
 (d/'out').mkdir(parents=True,exist_ok=True)
 src=Path('six-inputs')/g
 full=src.exists()
 if full:
  bases=[Path('six17-'+g+'-author')]
 else:
  src=Path('hold-inputs')/(g+'-author')
  assert set(read(src/'plan.json')['question_ids'])==fresh
  bases=[Path(prefix+'-'+g+'-author') for prefix in ('verify4','extend4')]
 keep=[i for i,q in enumerate(plan['question_ids']) if full or q not in fresh]
 assert len(keep)==(1000 if full else 286)
 subset={k:[plan[k][i] for i in keep] for k in ['question_ids','original_doc_ids','image_ids']}
 (d/'plan.json').write_text(json.dumps(subset))
 (d/'registered.json').write_bytes((src/'registered.json').read_bytes())
 for f in ('per_question_scores.jsonl','input_tensor_trace.jsonl','token_trace.jsonl'):
  lookup={}
  for b in bases:
   idx=read(b/'evaluation-plan.json')['question_ids']
   r=rows(b/f)
   assert len(r)==len(idx)
   for i,v in enumerate(r):
    assert v['doc_id']==i and v.get('question_id',idx[i])==idx[i]
    lookup[idx[i]]=v
  assert len(lookup)==1000
  (d/'out'/f).write_text(''.join(json.dumps(dict(lookup[q],doc_id=j))+chr(10) for j,q in enumerate(subset['question_ids'])))
 print(g,len(keep),flush=True)
