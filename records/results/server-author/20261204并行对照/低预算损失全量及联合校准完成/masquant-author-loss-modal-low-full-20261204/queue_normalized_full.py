"""Load-balanced full TextVQA/OCRBench jobs under the shared GPU leases."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

WORK=Path(__file__).resolve().parent
PROJECT=Path('/homeC/wujiaheng/masquant-repro')
LOCKS=WORK.parent/'masquant-full-groups-20261201'


def save(name,value):
 p=WORK/name;t=p.with_suffix('.partial');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)


def main():
 with (WORK/'controller.lock').open('a') as controller:
  fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while not (WORK/'registered.json').exists():time.sleep(5)
  spec=json.loads((WORK/'registered.json').read_text());names=['ocrbench',*[f'textvqa-{i}' for i in range(10)],'textvqa-long'];active={};failed=[];complete={}
  (WORK/'attempts').mkdir(exist_ok=True)
  while True:
   for name,(p,lease,log,gpu,out) in list(active.items()):
    if p.poll() is None:continue
    log.close();lease.close();del active[name]
    marker=out/'done.json';good=p.returncode==0 and marker.exists() and json.loads(marker.read_text()).get('verified')
    save('last-completion.json',{'part':name,'returncode':p.returncode,'verified':bool(good),'time':time.strftime('%F %T')})
    if good:complete[name]=str(out)
    else:failed.append(name)
   pending=[n for n in names if n not in active and n not in complete and n not in failed]
   if not pending and not active:break
   prior=json.loads((WORK.parent/'masquant-author-loss-modal-full-20261204/status.json').read_text())
   dispatched=set(prior.get('active',{}))|set(prior.get('complete',{}))|set(prior.get('failed',[]))
   if len(dispatched)<12:
    save('status.json',{'phase':'waiting for all author-loss full jobs to dispatch','active':{},'complete':complete,'failed':failed,'time':time.strftime('%F %T')});time.sleep(5);continue
   for gpu in (0,1,2,3):
    if not pending:break
    reservation=LOCKS/'gpu-reservations.json'
    if reservation.exists() and str(gpu) in json.loads(reservation.read_text()):continue
    lease=(LOCKS/f'gpu-{gpu}.lock').open('a')
    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lease.close();continue
    pre=['nvidia-smi','-i',str(gpu)];clients=subprocess.check_output(pre+['--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();free=int(subprocess.check_output(pre+['--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
    name=pending[0];cap=spec['parts'][name]['cap_mib']
    if clients or free<cap+900:lease.close();continue
    pending.pop(0);attempt=WORK/'attempts'/(name+'.try001');attempt.mkdir(exist_ok=False);out=attempt/'results';log=(attempt/'evaluation.log').open('x')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HOME=str(PROJECT/'.hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TMPDIR=str(WORK/'tmp'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTORCH_ALLOC_CONF='expandable_segments:True')
    cmd=[str(PROJECT/'.venv-fa312/bin/python'),'-u',str(WORK/'eval_normalized_full.py'),'--work',str(WORK),'--part',name,'--output',str(out)]
    p=subprocess.Popen(cmd,cwd=WORK,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(controller.fileno(),lease.fileno()))
    active[name]=p,lease,log,gpu,out
   save('status.json',{'phase':'full evaluation','active':{n:{'pid':x[0].pid,'gpu':x[3]} for n,x in active.items()},'complete':complete,'failed':failed,'time':time.strftime('%F %T')});time.sleep(5)
  save('status.json',{'phase':'review required' if failed else 'all partitions complete; official aggregation pending','complete':complete,'failed':failed,'time':time.strftime('%F %T')})


if __name__=='__main__':main()
