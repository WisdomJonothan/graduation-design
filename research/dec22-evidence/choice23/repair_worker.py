import os,sys,time,subprocess as sp,fcntl,datetime
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
gpu=sys.argv[1]; assert gpu in ['0','1','3']
def log(*x):print(datetime.datetime.now().isoformat(timespec='seconds'),*x,flush=True)
def lock(f):
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
 except BlockingIOError:return False
def free():
 def q(k,s):return sp.check_output(['nvidia-smi','-i',gpu,'--query-'+k+'='+s,'--format=csv,noheader,nounits'],text=True,timeout=10).strip()
 if q('compute-apps','pid'):return False
 mem,u=map(int,q('gpu','memory.free,utilization.gpu').split(','))
 return mem>=23000 and u<15
def tasks():
 for line in P('repair_jobs.txt').read_text().strip().splitlines():
  if not line or line.startswith('#'):continue
  mode,case,arm=line.split()
  assert mode in ['repair'] and arm in ['bf','mas','mas2','splitbf','split'] and case in ['small','real','real_next']
  yield '-'.join((mode,case,arm)),mode,case,arm
def finished(k):return P(k,'done.json').exists() or P(k+'.failed').exists()
def work():
 if not free():return
 with open('/homeB/wujiaheng/masquant-full-groups-20261201/gpu-'+gpu+'.lock','a') as card:
  if not lock(card):return
  for k,mode,case,arm in tasks():
   if finished(k) or P(k).exists():continue
   with open(k+'.lock','a') as fd:
    if not lock(fd) or finished(k) or P(k).exists():continue
    time.sleep(3)
    if not free() or P('STOP').exists() or P('../STOP').exists():return
    py='/homeB/wujiaheng/masquant-splitq-stage-20261202/.eval-venv/bin/python' if arm.startswith('split') else '/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HF_DATASETS_OFFLINE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    log('start',k)
    with open(k+'.log','a') as f:
     p=sp.run([py,'-u',mode+'.py',arm,k,'--case',case],env=env,stdout=f,stderr=sp.STDOUT,pass_fds=(card.fileno(),fd.fileno()))
    if p.returncode or not P(k,'done.json').exists():P(k+'.failed').write_text(str(p.returncode))
    log('exit',k,p.returncode);return
worker=open('repair-worker-'+gpu+'.lock','a')
assert lock(worker)
log('ready',gpu)
deadline=time.monotonic()+16*3600
while time.monotonic()<deadline:
 if P('STOP').exists() or P('../STOP').exists():break
 if all(finished(k) for k,*_ in tasks()):break
 if len(list(P().glob('*.failed')))>=2:log('inspect errors');break
 try:work()
 except (OSError,sp.SubprocessError,ValueError) as e:log('retry',str(e))
 time.sleep(6)
log('stopped')

