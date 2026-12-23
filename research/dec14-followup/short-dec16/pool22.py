import json,sys,subprocess as sp,os,time,fcntl,datetime
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
gpu=sys.argv[1]
assert gpu in ('0','1','3')
jobs=json.loads(P('jobs22.json').read_text())
py='/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python'
entry={'textgate':'textgate22','docgate':'doc18','ocrgate':'ocr18full'}
def log(*a):print(datetime.datetime.now().isoformat(timespec='seconds'),*a,flush=True)
def lock(f):
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
 except BlockingIOError:return False
def query(s,fields):
 return sp.check_output(['nvidia-smi','-i',gpu,'--query-'+s+'='+fields,'--format=csv,noheader,nounits'],timeout=12,text=True).strip()
def free():
 if query('compute-apps','pid'):return 0
 mem,use=map(int,query('gpu','memory.free,utilization.gpu').split(','))
 return mem if use<10 else 0
def pending():
 for m,g in jobs:
  key=m+'-'+g+'-author'
  if not (P(key)/'diagnostic-summary.json').exists() and not P(key+'.exit22').exists():yield m,g,key
def attempt():
 mem=free()
 if mem<14000:return
 if gpu=='3' and not P('docgate-draw2-seed2-author/diagnostic-summary.json').exists() and any('doc22next.sh' in p.read_text(errors='ignore') for p in [P('/proc/2722762/cmdline')] if p.exists()):return
 with open('/homeB/wujiaheng/masquant-full-groups-20261201/gpu-'+gpu+'.lock','a') as card:
  if not lock(card):return
  for m,g,key in pending():
   need=14000 if m=='textgate' else 23000
   if mem<need:continue
   with open(key+'.lock','a') as job:
    if not lock(job):continue
    if P(key).exists() or P(key+'.exit22').exists():continue
    time.sleep(4)
    if free()<need:return
    log('start',key)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTORCH_ALLOC_CONF='expandable_segments:True',HF_DATASETS_OFFLINE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
    with open(key+'-pool22.log','x') as f:
     r=sp.run([py,'-u',str(P(entry[m]+'.py').resolve()),'--work',str((P('only18-inputs')/(g+'-author')).resolve()),'--arm','author','--output',str(P(key).resolve())],env=env,stdout=f,stderr=sp.STDOUT,pass_fds=(job.fileno(),card.fileno()))
    code=r.returncode or (0 if (P(key)/'diagnostic-summary.json').exists() else 99)
    P(key+'.exit22').write_text(str(code));log('exit',key,code)
    return
worker=open('worker22-'+gpu+'.lock','a')
assert lock(worker)
assert P(py).is_file() and all(P(x+'.py').is_file() for x in entry.values())
log('ready',gpu,len(list(pending())))
while list(pending()):
 try:attempt()
 except (sp.SubprocessError,OSError,ValueError) as e:log(str(e))
 time.sleep(12)
log('finished')
