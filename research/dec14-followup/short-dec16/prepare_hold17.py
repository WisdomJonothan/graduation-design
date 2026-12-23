from pathlib import Path
import json
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
base=Path('extend4-draw1-seed3-author')
src=Path('../experiment-2-draw1-seed3-full/author')
plan=read(src/'plan.json')
excluded=set()
pix=set()
images=set()
for w in ('verify4-draw1-seed3-author','last17-draw1-seed3-mean'):
 d=Path(w)
 for row in rows(d/'input_tensor_trace.jsonl'):
  excluded.add(row['question_id']);pix.add(row['inputs']['pixel_values']['sha256'])
 images.update(read(d/'evaluation-plan.json')['image_ids'])
assert len(excluded)==256
keep=[i for i,x in enumerate(rows(base/'input_tensor_trace.jsonl')) if x['question_id'] not in excluded and x['inputs']['pixel_values']['sha256'] not in pix and plan['image_ids'][i] not in images]
assert len(keep)==714
for g in ('draw1-seed3','draw1-seed4','draw2-seed4'):
 d=Path('hold-inputs')/(g+'-author')
 src=Path('../experiment-2-'+g+'-full/author')
 assert read(src/'plan.json')==plan
 b=Path('extend4-'+g+'-author')
 (d/'out').mkdir(parents=True,exist_ok=True)
 (d/'plan.json').write_text(json.dumps({k:[v[i] for i in keep] for k,v in plan.items()}))
 (d/'registered.json').write_bytes((src/'registered.json').read_bytes())
 for name in ('per_question_scores.jsonl','input_tensor_trace.jsonl','token_trace.jsonl'):
  r=rows(b/name)
  assert len(r)==872 and all(x['doc_id']==i for i,x in enumerate(r))
  (d/'out'/name).write_text(''.join(json.dumps(dict(r[i],doc_id=j))+chr(10) for j,i in enumerate(keep)))
print(len(keep))
