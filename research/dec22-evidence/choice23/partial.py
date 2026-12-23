import json,time,sys,os
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
def read(case,arm):
 p=P('trace-'+case+'-'+arm,'rows.jsonl')
 if not p.exists():return {}
 data={}
 with p.open() as f:
  for l in f:
   if not l.endswith('\n'):break
   r=json.loads(l);data[r['id'],r['side']]=r
 return data
def run():
 summary={}
 for case in ['small','real','real_next']:
  for teacher,model in [('bf','mas'),('bf','mas2'),('splitbf','split')]:
   bf=read(case,teacher);q=read(case,model)
   keys=bf.keys() & q.keys()
   if not keys:continue
   errors=[];skip=0
   for k in sorted(keys):
    r=bf[k];s=q[k]
    assert r['source']==s['source'] and s['first_match']
    if not r['accepted'] or s['accepted']:continue
    if r['free']['ids']!=r['yes']['ids']:skip+=1;continue
    i=s['free_first'];v=s['yes']
    errors.append(dict(id=k[0],side=k[1],target=v['text'],answer=s['free']['text'],position=i+1,end=i==v['words'],second=v['rank'][i]==2 and v['ties'][i]==1))
   summary[case+'-'+model]=dict(aligned=len(keys),excluded=skip,errors=len(errors),second=sum(x['second'] for x in errors),content_errors=sum(not x['end'] for x in errors),content_second=sum(x['second'] and not x['end'] for x in errors),stop_errors=sum(x['end'] for x in errors),stop_second=sum(x['second'] and x['end'] for x in errors),examples=errors)
 p=P('partial.tmp');p.write_text(json.dumps(summary,indent=2));p.replace('partial.json')
 return summary
for i in range(1800 if '--watch' in sys.argv else 1):
 if P('STOP').exists() or P('../STOP').exists():break
 v=run()
 if '--watch' not in sys.argv:
  for k,d in v.items():print(k,*list(d.values())[:-1])
  break
 if len(list(P().glob('*/done.json')))>=30 or len(list(P().glob('*.failed')))>=2:break
 time.sleep(30)

