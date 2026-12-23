from pathlib import Path
from tokenizers import Tokenizer
import json,time,sys
from statistics import mean
tok=Tokenizer.from_file('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct/tokenizer.json')
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def test(w,b,n):
 acts=sorted(json.loads((w/'decisions.json').read_text()),key=lambda x:x['doc_id'])
 seq=[rows(d/'token_trace.jsonl') for d in (b,w)]
 scores=[rows(d/'per_question_scores.jsonl') for d in (b,w)]
 assert rows(b/'input_tensor_trace.jsonl')==rows(w/'input_tensor_trace.jsonl')
 assert all(len(x)==n for x in [acts,*seq,*scores])
 assert json.loads((w/'coverage.json').read_text())['counts']==[n]*252
 before=[];after=[];filtered=[];skipped=0
 for i,(r,t,u,x,y) in enumerate(zip(acts,*seq,*scores)):
  assert all(v['doc_id']==i for v in (r,t,u,x,y)) and t['input_ids']==u['input_ids'] and x['question_id']==y['question_id']
  assert t['output_ids'][0]==r.get('post_penalty_top',r['ids'][0])
  if r['swap']:assert u['output_ids'][0]==r['ids'][1]
  else:assert u['output_ids']==t['output_ids']
  a,c=[tok.decode([j]).strip().casefold() for j in r['ids']]
  skip=r['swap'] and (a.startswith(c) or c.startswith(a) or chr(65533) in a+c)
  before.append(x['score']);after.append(y['score']);filtered.append(x['score'] if skip else y['score']);skipped+=skip
 return dict(n=n,swaps=sum(r['swap'] for r in acts),skipped=skipped,base=mean(before)*100,raw=mean(after)*100,filtered=mean(filtered)*100,better=sum(a>b for a,b in zip(filtered,before)),worse=sum(a<b for a,b in zip(filtered,before)))
if '--test' in sys.argv:
 print(test(Path('rerank17-draw1-seed3-author'),Path('verify4-draw1-seed3-author'),128));sys.exit()
report={}
for i in range(720):
 for g in ['draw1-seed3','draw2-seed4','draw1-seed4']:
  w=Path('hold17-'+g+'-author')
  if g in report or not (w/'diagnostic-summary.json').exists():continue
  report[g]=test(w,Path('hold-inputs')/(g+'-author/out'),714)
  print(g,report[g],flush=True)
  Path('hold17-report.json').write_text(json.dumps(report,indent=2))
 if len(report)==3 or '--watch' not in sys.argv:break
 time.sleep(90)
