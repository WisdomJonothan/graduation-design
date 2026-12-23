"""Review matched outputs and authorize a bounded single-block diagnostic when useful."""
from pathlib import Path as P
from statistics import mean
import os,sys,time,json,math,datetime,fcntl
os.chdir(P(__file__).resolve().parent)
guard=open('monitor.lock','a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):return json.loads(P(p).read_text())
def save(name,v):
 t=P(name+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(name)
def finished(folder,k):return (P(folder)/k/'done.json').is_file()
def result(folder,k):
 d=P(folder)/k
 if not finished(folder,k):return None
 a=[json.loads(l) for l in (d/'rows.jsonl').read_text().splitlines()]
 data=read('cache/dev.json' if folder=='runs' else 'real/dev.json')
 assert len(a)==len(data)==64 and len(set(x['id'] for x in a))==64
 for x,r in zip(a,data):
  assert x['id']==r['id'] and x['inputs']==r['inputs'] and math.isfinite(x['D'])
  assert x['pair']==(x['ok_a'] and x['ok_b'])
  assert x['sign']==(x['d_a']>0>x['d_b'])
 assert abs(mean(r['pair'] for r in a)*100-read(d/'done.json')['all']['pair'])<1e-6
 return a
def compare(ref,data):
 z=list(zip(ref,data))
 assert len(z)==64 and all(x['id']==y['id'] and x['inputs']==y['inputs'] for x,y in z)
 loss=[(x,y) for x,y in z if x['pair'] and not y['pair']]
 kept=[(x,y) for x,y in z if x['pair'] and y['pair']]
 def err(v):return mean(abs(x['D']-y['D']) for x,y in v) if v else None
 out=dict(n=64,ref_full=sum(x['pair'] for x in ref),full=sum(x['pair'] for x in data),lost=len(loss),gained=sum(not x['pair'] and y['pair'] for x,y in z),ref_prefers_correct=sum(x['sign'] for x in ref),prefers_correct=sum(x['sign'] for x in data),lost_but_prefers_correct=sum(y['sign'] for x,y in loss),mean_abs_shift_error=err(z),error_on_lost=err(loss),error_on_kept=err(kept),lost_ids=[x['id'] for x,y in loss])
 if 'flip' in data[0]:
  out.update(background_flips=sum(x['flip'] for x in data),ref_background_flips=sum(x['flip'] for x in ref),digit_shift_error=mean(abs(x['digit_D']-y['digit_D']) for x,y in z),background_change=mean(x['noise'] for x in data),teacher_background_change=mean(x['noise'] for x in ref))
 return out
def check():
 report={'time':datetime.datetime.now().isoformat(timespec='seconds'),'progress':{},'failures':[]}
 complete=True
 for folder,keys in [('runs',['bf','splitbf','mas','mas2','split']),('real_runs',['bf','splitbf','mas','split'])]:
  comparisons=report[folder]={}
  for k in keys:
   p=P(folder)/k
   if (P(folder)/(k+'.failed')).exists():report['failures'].append(str(p))
   if not finished(folder,k):complete=False
   if (p/'rows.jsonl').exists():report['progress'][str(p)]=len((p/'rows.jsonl').read_text().splitlines())
   if k in ('bf','splitbf'):continue
   ref='splitbf' if k=='split' else 'bf'
   a,b=result(folder,ref),result(folder,k)
   if a and b:comparisons[k]=compare(a,b)
  if 'mas' in comparisons and 'split' in comparisons:
   comparisons['common_lost']=sorted(set(comparisons['mas']['lost_ids'])&set(comparisons['split']['lost_ids']))
 if all(k in report['runs'] for k in ['mas','mas2','split']) and not P('layers.json').exists():
  tasks=[]
  for k in ('mas','split'):
   d=report['runs'][k]
   if d['ref_full']>=52 and d['lost']>=8:
    log='chk-sp.log' if k=='split' else 'chk-mas.log'
    assert 'strict weight checks passed' in P(log).read_text()
    tasks.extend([[k,i] for i in [0,6,13,20,27,35]])
  save('layers.json',tasks)
 if P('layers.json').exists():
  report['layer_plan']=read('layers.json')
  report['layers']={}
  for k,i in report['layer_plan']:
   name=k+'-L'+str(i)
   if P('runs',name+'.failed').exists():report['failures'].append(name)
   data=result('runs',name)
   if not data:complete=False;continue
   original=result('runs',k)
   bf=result('runs','bf' if k=='mas' else 'splitbf')
   report['layers'][name]=dict(compared_with_unmodified=compare(original,data),compared_with_float=compare(bf,data))
 report['complete']=complete
 save('status.json',report)
 return complete
for _ in range(6480):
 if check() or '--watch' not in sys.argv or P('STOP').exists():break
 time.sleep(15)
