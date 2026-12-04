"""Shared GPU leases for one registered smoke/full calibration arm."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--launcher',required=True);ap.add_argument('--gpus',nargs='+',type=int,required=True)
    a=ap.parse_args();stage=a.stage.resolve();project=Path('/homeC/wujiaheng/masquant-repro');locks=stage.parent/'masquant-full-groups-20261201'
    def save(name,value):
        p=stage/name;t=p.with_suffix('.partial');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
    def query(gpu,field,kind='gpu'):
        return subprocess.check_output(['nvidia-smi','-i',str(gpu),f'--query-{kind}={field}','--format=csv,noheader,nounits'],text=True).strip()
    with (stage/'queue.lock').open('a') as controller:
        fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            selected=None
            for gpu in a.gpus:
                lease=(locks/f'gpu-{gpu}.lock').open('a')
                try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:lease.close();continue
                free=int(query(gpu,'memory.free'));clients=query(gpu,'pid','compute-apps')
                if clients or free<20000:lease.close();continue
                selected=gpu,lease;break
            if selected:break
            save('resource-status.json',{'phase':'waiting for clear GPU','time':time.strftime('%F %T')});time.sleep(10)
        gpu,lease=selected
        try:
            save('resource-admission.json',{'gpu':gpu,'free_mib':int(query(gpu,'memory.free')),'torch_cap_mib':8192,'compute_clients_before':[],'time':time.strftime('%F %T')})
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TMPDIR=str(stage/'tmp'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HOME=str(project/'.hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
            for phase in ('smoke','full'):
                if (stage/f'{phase}-done.json').exists():continue
                cmd=[str(project/'.venv-fa312/bin/python'),'-u',str(stage/a.launcher),'--stage',str(stage),'--project',str(project),'--phase',phase]
                with (stage/f'{phase}-launcher.log').open('x') as log:
                    p=subprocess.Popen(cmd,cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(controller.fileno(),lease.fileno()))
                    save('resource-status.json',{'phase':phase,'pid':p.pid,'gpu':gpu,'time':time.strftime('%F %T')})
                    while p.poll() is None:
                        if int(query(gpu,'memory.free'))<1536:
                            os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=15);raise RuntimeError('Stopped own calibration to preserve GPU reserve')
                        time.sleep(5)
                    if p.returncode:raise RuntimeError(f'{phase} failed; all attempt logs preserved')
                result=json.loads((stage/f'{phase}-done.json').read_text());assert result['verified']
            save('resource-status.json',{'phase':'training complete; matching CMC pending','gpu':gpu,'time':time.strftime('%F %T')})
        except Exception as e:
            save('queue-failure.json',{'error':repr(e),'time':time.strftime('%F %T')});raise
        finally:lease.close()


if __name__=='__main__':main()
