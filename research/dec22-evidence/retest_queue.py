import datetime,json,os,fcntl,subprocess as sp,sys,time
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
gpu=sys.argv[1];assert gpu in ['0','1','3']
out=P('retest22');out.mkdir(exist_ok=True)
def lock(fd):
 try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
 except BlockingIOError:return False
def read(p):return json.loads(p.read_text())
def done(k):return (out/k/'done.json').exists()
def log(*x):print(datetime.datetime.now().isoformat(timespec='seconds'),*x,flush=True)
def jobs():
 for case in ['small','real']:
  for j in [-1,0,35]:
   yield case+('-base' if j==-1 else '-L'+str(j)),'mas2',j
def ready():
 # Give all original scans and generation replays priority.
 prior=[P('scan22',c+'-L'+str(j)) for c,j in read(P('scan_jobs.json'))]
 prior.extend(P('diverge22',k) for k in ('bf','mas','splitbf','split'))
 return all(x.exists() or x.with_suffix('.failed').exists() for x in prior)
def free():
 def q(k,s):return sp.check_output(['nvidia-smi','-i',gpu,'--query-'+k+'='+s,'--format=csv,noheader,nounits'],text=True,timeout=10).strip()
 if q('compute-apps','pid'):return False
 mem,u=map(int,q('gpu','memory.free,utilization.gpu').split(','))
 return mem>=23000 and u<15
def poll():
 if not free():return
 with open('/homeB/wujiaheng/masquant-full-groups-20261201/gpu-'+gpu+'.lock','a') as card:
  if not lock(card):return
  for key,arm,j in jobs():
   if done(key) or (out/key).exists() or (out/(key+'.failed')).exists():continue
   with (out/(key+'.lock')).open('a') as job:
    if not lock(job) or (out/key).exists() or (out/(key+'.failed')).exists():continue
    time.sleep(4)
    if not free():return
    py='/homeB/wujiaheng/masquant-splitq-stage-20261202/.eval-venv/bin/python' if arm.startswith('split') else '/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HF_DATASETS_OFFLINE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    log('start',key)
    with (out/(key+'.log')).open('a') as fd:
     p=sp.run([py,'-u',key.split('-')[0]+'_probe.py',arm,str(out/key),'--layer',str(j)],env=env,stdout=fd,stderr=sp.STDOUT,pass_fds=(job.fileno(),card.fileno()))
    if p.returncode or not done(key):(out/(key+'.failed')).write_text(str(p.returncode))
    log('exit',key,p.returncode)
    return
worker=open('retest-worker'+gpu+'.lock','a')
assert lock(worker)
log('ready',gpu)
for i in range(6480):
 if P('STOP').exists():break
 if not ready():time.sleep(30);continue
 if all(done(k) or (out/(k+'.failed')).exists() for k,a,j in jobs()):break
 if sum((out/(k+'.failed')).exists() for k,a,j in jobs())>=3:
  log('failure limit');break
 try:poll()
 except (OSError,sp.SubprocessError,ValueError) as e:log('retry',str(e))
 time.sleep(10)
log('stopped')
