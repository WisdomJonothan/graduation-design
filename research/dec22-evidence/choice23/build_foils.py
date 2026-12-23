from pathlib import Path as P
import json
base=P(__file__).resolve().parent
def load(p):return json.loads((base.parent/p).read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(z) for z in (base.parent/p/'rows.jsonl').read_text().splitlines()]
a=load('real128_score.json')['answers']
sets=[]
for case in ['small','real']:
 data={r['id']:r for r in load(case+'/dev.json')}
 for x in rows(case+'_runs/mas'):
  ref=data[x['id']]
  for k in 'ab':
   if case=='real':
    q=str(ref['qids']['ab'.index(k)])
    if a['bf'][q]['score']!=1 or a['mas'][q]['score']!=0:continue
    assert x['pred_'+k]==a['mas'][q]['pred']
   elif x['ok_'+k]:continue
   foil=x['pred_'+k].strip().lower()
   assert foil not in (ref['a'],ref['b']) and len(foil)>0
   sets.append(dict(case=case,id=x['id'],side=k,foil=foil,goal=ref[k],qid=q if case=='real' else None))
print(len(sets))
assert sum(x['case']=='small' for x in sets)==9 and len(sets)==20
(base/'foils.json').write_text(json.dumps(sets,indent=2),encoding='utf8')
