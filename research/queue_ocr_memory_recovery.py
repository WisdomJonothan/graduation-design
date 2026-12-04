"""Retry only memory failures, retaining the original failed attempt unchanged."""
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
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
    f=p.with_suffix('.partial');f.write_text(json.dumps(value,indent=2)+'\n');f.replace(p)


def main():
    source=WORK/'attempts/ocrbench.try001/results';attempt=WORK/'attempts/ocrbench.memory-recovery001';attempt.mkdir(exist_ok=False);out=attempt/'results'
    failures=[json.loads(s) for s in (source/'failures.jsonl').read_text().splitlines()];assert len(failures)==8 and all(r['error']=='OutOfMemoryError' for r in failures)
    registration={'original_output':str(source),'original_failure_sha256':sha(source/'failures.jsonl'),'regenerate_doc_ids':[r['doc_id'] for r in failures],'memory_cap_mib':22500,'numerical_or_scoring_changes':False,'registered_at':time.strftime('%F %T')}
    save(attempt/'registered.json',registration)
    with (WORK/'recovery-controller.lock').open('a') as control:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            launched=False
            for gpu in [2,3,1,0]:
                lease=(LOCKS/f'gpu-{gpu}.lock').open('a')
                try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lease.close();continue
                clients=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
                free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                if clients or free<23400:lease.close();continue
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HOME=str(PROJECT/'.hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TMPDIR=str(WORK/'tmp'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTORCH_ALLOC_CONF='expandable_segments:True')
                with (attempt/'evaluation.log').open('x') as log:
                    proc=subprocess.Popen([str(PROJECT/'.venv-fa312/bin/python'),'-u',str(WORK/'eval_normalized_full.py'),'--work',str(WORK),'--part','ocrbench','--output',str(out),'--recover-ocr-from',str(source),'--gpu-cap-mib','22500'],cwd=WORK,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),control.fileno()))
                    save(attempt/'active.json',{'pid':proc.pid,'gpu':gpu});rc=proc.wait()
                lease.close();assert rc==0 and read(out/'done.json')['verified'],f'Recovery failed, inspect {attempt}'
                save(WORK/'partition-recoveries.json',{'ocrbench':{'output':str(out),'registered':str(attempt/'registered.json'),'done_sha256':sha(out/'done.json')}})
                status=read(WORK/'status.json');save(WORK/'status-before-memory-recovery.json',status);status['complete']['ocrbench']=str(out);status['failed'].remove('ocrbench');status.update(phase='all partitions complete; recovered eight memory failures',time=time.strftime('%F %T'));save(WORK/'status.json',status)
                launched=True;break
            if launched:break
            time.sleep(10)
        for script in ['aggregate_normalized_full.py','audit_normalized_full.py']:
            subprocess.run([str(PROJECT/'.venv-fa312/bin/python'),str(WORK/script),str(WORK)],cwd=WORK,check=True)


if __name__=='__main__':main()
