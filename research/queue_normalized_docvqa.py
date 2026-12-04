"""Use free leased GPUs after all primary full-evaluation jobs are dispatched."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

WORK=Path(__file__).resolve().parent
PROJECT=Path('/homeC/wujiaheng/masquant-repro')
FULL=WORK.parent/'masquant-normalized-modal-full-20261204'
LOCKS=WORK.parent/'masquant-full-groups-20261201'


def save(value):
    f=WORK/'queue-status.partial';f.write_text(json.dumps(value,indent=2)+'\n');f.replace(WORK/'queue-status.json')


def main():
    with (WORK/'controller.lock').open('a') as control:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=json.loads((WORK/'registered.json').read_text());names=list(spec['arms']);active={};complete={};failed=[]
        for name in names:
            out=WORK/'attempts'/(name+'.try001')/'results';marker=out/'done.json'
            if marker.exists() and json.loads(marker.read_text()).get('verified'):complete[name]=str(out)
            elif out.parent.exists():failed.append(name)
        (WORK/'attempts').mkdir(exist_ok=True)
        while True:
            for name,(p,lease,log,gpu,out) in list(active.items()):
                if p.poll() is None:continue
                log.close();lease.close();del active[name];done=out/'done.json'
                if p.returncode==0 and done.exists() and json.loads(done.read_text()).get('verified'):complete[name]=str(out)
                else:failed.append(name)
            pending=[n for n in names if n not in active and n not in complete and n not in failed]
            if not pending and not active:break
            full=json.loads((FULL/'status.json').read_text());dispatched=set(full.get('active',{}))|set(full.get('complete',{}))|set(full.get('failed',[]))
            if len(dispatched)==12:
                for gpu in range(4):
                    if not pending:break
                    reservation=LOCKS/'gpu-reservations.json'
                    if reservation.exists() and str(gpu) in json.loads(reservation.read_text()):continue
                    lease=(LOCKS/f'gpu-{gpu}.lock').open('a')
                    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:lease.close();continue
                    clients=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
                    free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                    if clients or free<22900:lease.close();continue
                    name=pending.pop(0);attempt=WORK/'attempts'/(name+'.try001');attempt.mkdir(exist_ok=False);out=attempt/'results';log=(attempt/'evaluation.log').open('x')
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HOME=str(PROJECT/'.hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TMPDIR=str(WORK/'tmp'),HF_DATASETS_CACHE=str(WORK/'datasets-cache'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTORCH_ALLOC_CONF='expandable_segments:True')
                    p=subprocess.Popen([str(PROJECT/'.venv-fa312/bin/python'),'-u',str(WORK/'eval_normalized_docvqa.py'),'--work',str(WORK),'--arm',name,'--output',str(out)],cwd=WORK,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(control.fileno(),lease.fileno()))
                    active[name]=p,lease,log,gpu,out
            save({'phase':'confirmation' if active else 'waiting for primary full jobs to dispatch','active':{n:{'pid':x[0].pid,'gpu':x[3]} for n,x in active.items()},'complete':complete,'failed':failed,'time':time.strftime('%F %T')});time.sleep(10)
        save({'phase':'review required' if failed else 'all four matched arms complete','complete':complete,'failed':failed,'time':time.strftime('%F %T')})
        if not failed:
            subprocess.run([str(PROJECT/'.venv-fa312/bin/python'),str(WORK/'audit_normalized_docvqa.py'),str(WORK)],cwd=WORK,check=True)


if __name__=='__main__':main()
