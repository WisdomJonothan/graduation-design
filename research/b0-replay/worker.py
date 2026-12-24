import os,sys,time,fcntl,json,subprocess as sp
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D.parent)
gpu=sys.argv[1]
assert gpu in ['0','1','3']
os.environ.update(CUDA_VISIBLE_DEVICES=gpu,HF_DATASETS_OFFLINE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
jobs=[(d,m) for d in sorted(D.glob('draw?-seed?')) for m in ['six17','only18','rank6','textgate22']]
assert len(jobs)==24
def free():
 def query(s):return sp.check_output(['nvidia-smi','-i',gpu,'--query-'+s,'--format=csv,noheader,nounits'],text=True).strip()
 mem,u=map(int,query('gpu=memory.free,utilization.gpu').split(','))
 return mem>=22000 and u<15 and not query('compute-apps=pid')
def run():
 with open('/homeB/wujiaheng/masquant-full-groups-20261201/gpu-'+gpu+'.lock','a') as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if not free():return
  time.sleep(8)
  if not free():return
  for d,m in jobs:
   p=d/m
   try:log=(d/(m+'.log')).open('x')
   except FileExistsError:continue
   print(time.ctime(),gpu,p)
   with log:
    rc=sp.call(['/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python','-u',str(D.parent/(m+'.py')),'--work',str(d),'--arm','mean','--output',str(p)],stdout=log,stderr=sp.STDOUT,pass_fds=(f.fileno(),))
   ok=rc==0 and (p/'diagnostic-summary.json').exists()
   if ok:
    r=json.loads((p/'diagnostic-summary.json').read_text())
    ok=r['n']==1000 and r.get('actual_first_mismatches',0)==0
   (d/(m+('.ok' if ok else '.failed'))).write_text(str(rc))
   print(time.ctime(),ok)
   return
print(time.ctime(),'waiting',gpu,len(jobs))
while any(not (d/(m+'.log')).exists() for d,m in jobs):
 if len(list(D.glob('draw*/*.failed')))>=3:break
 try:run()
 except sp.CalledProcessError:pass
 time.sleep(40)
