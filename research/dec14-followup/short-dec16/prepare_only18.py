import json
from pathlib import Path
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
root=Path('..')
plan=read(root/'experiment-2-frozen1000.json')
q=plan['question_ids']
img=plan['image_ids']
keep=set(map(str,read(root/'clean-membership.json')['repeat_retained']))
def paths(g,a):
 if a=='new':
  if Path('six-inputs',g).exists():return [(Path('six17-'+g+'-author'),None)]
  return [(Path(p+'-'+g+'-author'),None) for p in ['verify4','extend4']]
 if g=='draw1-seed2':
  name={'author':'author-loss-modal-full-20261204','mean':'normalized-modal-full-20261204','bt25':'bt25-full-20261209'}[a]
  return [(Path('/homeB/wujiaheng/masquant-'+name)/f'attempts/textvqa-{i}.try001/results',None) for i in range(10)]
 if g in ['draw2-seed2','draw2-seed3']:
  old='seed2-matched-20261212/textvqa-1000/out-' if g.endswith('2') else 'textvqa-seed3-1000/out-v2-'
  return [(Path('../../'+old+a+'-high'),keep),(root/'experiment-2-draw2-extension'/g.split('-')[1]/('out-'+a+'-high'),None)]
 return [(root/'experiment-2-screening'/(g+'-'+a)/'out',None),(root/('experiment-2-'+g+'-full')/a/'out',None)]
groups=read(Path('six17-report.json'))['groups']
for g in groups:
 d=Path('only18-inputs')/(g+'-author')
 (d/'out').mkdir(parents=True,exist_ok=True)
 (d/'registered.json').write_bytes((Path('rank6-inputs')/(g+'-author')/'registered.json').read_bytes())
 (d/'plan.json').write_text(json.dumps({k:plan[k] for k in ['question_ids','image_ids','original_doc_ids']}))
 fs=['per_question_scores.jsonl','input_tensor_trace.jsonl','token_trace.jsonl']
 results={}
 for folder,eligible in paths(g,'author'):
  data=[rows(folder/f) for f in fs]
  assert len(set(map(len,data)))==1
  for a,b,c in zip(*data):
   i=int(a['question_id'])
   if i not in q or (eligible!=None and str(i) not in eligible):continue
   assert i not in results and a['doc_id']==b['doc_id']==c['doc_id'] and int(b['question_id'])==i
   results[i]=[a,b,c]
 assert len(results)==1000
 assert abs(sum(v[0]['score'] for v in results.values())/10-groups[g]['all']['base'])<1e-5
 for j,f in enumerate(fs):
  (d/'out'/f).write_text(''.join(json.dumps(dict(results[i][j],doc_id=k))+chr(10) for k,i in enumerate(q)))
 print(g,flush=True)
