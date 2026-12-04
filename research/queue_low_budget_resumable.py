"""Continue the low-budget queue after freeing GPU2 at the user's request."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

WORK=Path(__file__).resolve().parent
PROJECT=Path('/homeC/wujiaheng/masquant-repro')
LOCKS=WORK.parent/'masquant-full-groups-20261201'


def read(p):return json.loads(p.read_text())
def save(p,value):
    temp=p.with_suffix('.partial');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(p)
def reserved(gpu):
    p=LOCKS/'gpu-reservations.json';return p.exists() and str(gpu) in read(p)
def verified(out):
    p=out/'done.json'
    return p.exists() and read(p).get('verified') and read(p)['full_registration_sha256']==hashlib.sha256((WORK/'registered.json').read_bytes()).hexdigest()


class AdoptedProcess:
    def __init__(self,pid,out):self.pid,self.out=pid,out
    def poll(self):
        p=Path('/proc')/str(self.pid)/'cmdline'
        if p.exists():
            cmd=p.read_bytes().decode().replace('\x00',' ')
            if cmd and str(WORK/'eval_normalized_full.py') in cmd:return None
            if cmd:raise RuntimeError('Adopted PID was reused; inspect without killing it')
        return 0 if verified(self.out) else 1


def main():
    # The retained worker still owns an inherited descriptor for the old controller lock.
    # The old controller is stopped; this dedicated lease guards its replacement.
    with (WORK/'controller-after-gpu2-handoff.lock').open('a') as control:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=read(WORK/'registered.json');handoff=read(WORK/'gpu2-handoff.json');names=['ocrbench',*[f'textvqa-{i}' for i in range(10)],'textvqa-long']
        active={};complete={};failed=[]
        for name,job in handoff['retained_running_workers'].items():
            out=WORK/'attempts'/(name+'.try001')/'results'
            if verified(out):complete[name]=str(out);continue
            p=AdoptedProcess(job['pid'],out)
            if p.poll() is not None:raise RuntimeError('Retained worker ended without verification')
            active[name]=(p,None,None,job['gpu'],out)
        save(WORK/'gpu2-resume-audit.json',{'adopted_workers':handoff['retained_running_workers'],'deferred_retry':handoff['retry_part'],'original_partial_attempt_preserved':True,'stopped_predictions_preserved':handoff['completed_predictions_before_stop'],'scheduler_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'method_or_model_changes':False})
        while True:
            for name,(p,lease,log,gpu,out) in list(active.items()):
                rc=p.poll()
                if rc is None:continue
                if log is not None:log.close()
                if lease is not None:lease.close()
                del active[name]
                if rc==0 and verified(out):complete[name]=str(out)
                else:failed.append(name)
            pending=[n for n in names if n not in active and n not in complete and n not in failed]
            if not pending and not active:break
            for gpu in range(4):
                if not pending:break
                if reserved(gpu):continue
                lease=(LOCKS/f'gpu-{gpu}.lock').open('a')
                try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lease.close();continue
                name=pending[0];cap=spec['parts'][name]['cap_mib'];prefix=['nvidia-smi','-i',str(gpu)]
                clients=subprocess.check_output(prefix+['--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
                free=int(subprocess.check_output(prefix+['--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                if reserved(gpu) or clients or free<cap+900:lease.close();continue
                pending.pop(0);index=1
                while (WORK/'attempts'/(name+f'.try{index:03d}')).exists():index+=1
                if index>1 and name!=handoff['retry_part']:raise RuntimeError('Unexpected pre-existing attempt')
                attempt=WORK/'attempts'/(name+f'.try{index:03d}');attempt.mkdir();out=attempt/'results';log=(attempt/'evaluation.log').open('x')
                if index>1:
                    p=WORK/'partition-recoveries.json';mapping=read(p) if p.exists() else {};mapping[name]={'output':str(out),'reason':'Explicit GPU2 release for another user; preserve and replace partial attempt','handoff_record':str(WORK/'gpu2-handoff.json')};save(p,mapping)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HOME=str(PROJECT/'.hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TMPDIR=str(WORK/'tmp'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTORCH_ALLOC_CONF='expandable_segments:True')
                p=subprocess.Popen([str(PROJECT/'.venv-fa312/bin/python'),'-u',str(WORK/'eval_normalized_full.py'),'--work',str(WORK),'--part',name,'--output',str(out)],cwd=WORK,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),control.fileno()))
                active[name]=(p,lease,log,gpu,out)
            save(WORK/'status.json',{'phase':'full evaluation; GPU2 reserved for other users','active':{n:{'pid':x[0].pid,'gpu':x[3]} for n,x in active.items()},'complete':complete,'failed':failed,'reserved_gpus':list(read(LOCKS/'gpu-reservations.json')),'time':time.strftime('%F %T')});time.sleep(5)
        save(WORK/'status.json',{'phase':'review required' if failed else 'all partitions complete; official aggregation pending','complete':complete,'failed':failed,'reserved_gpus':list(read(LOCKS/'gpu-reservations.json')),'time':time.strftime('%F %T')})


if __name__=='__main__':main()
