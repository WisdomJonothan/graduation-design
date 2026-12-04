"""Run the missing joint-equal A4 control after dispatching the current full jobs."""
from pathlib import Path
import json
import os
import subprocess
import time
import fcntl


def main():
    w=Path(__file__).resolve().parent;project=Path('/homeC/wujiaheng/masquant-repro');py=project/'.venv-fa312/bin/python'
    with (w/'pipeline.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior=w.parent/'masquant-author-loss-modal-low-full-20261204/status.json'
        while True:
            d=json.loads(prior.read_text());dispatched=set(d.get('active',{}))|set(d.get('complete',{}))|set(d.get('failed',[]))
            if len(dispatched)==12:break
            (w/'pipeline-status.json').write_text(json.dumps({'phase':'waiting for current full jobs to dispatch','allowed_gpus':[0,1,3],'time':time.strftime('%F %T')},indent=2)+'\n');time.sleep(10)
        for name,cmd in [('calibration',[str(py),'-u',str(w/'queue_calibration_factorial.py'),'--stage',str(w),'--launcher','launch_train_joint_equal.py','--gpus','0','1','3']),('cmc-pilots',[str(py),'-u',str(w/'queue_factorial_postprocess.py'),'--stage',str(w),'--gpus','0','1','3'])]:
            (w/'pipeline-status.json').write_text(json.dumps({'phase':name,'allowed_gpus':[0,1,3],'time':time.strftime('%F %T')},indent=2)+'\n')
            with (w/(name+'-pipeline.log')).open('x') as log:subprocess.run(cmd,cwd=w,env=dict(os.environ,TMPDIR=str(w/'tmp'),OMP_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT,check=True)
        (w/'pipeline-status.json').write_text(json.dumps({'phase':'joint-equal calibration, matching CMC and both128 pilots complete; review next','allowed_gpus':[0,1,3]},indent=2)+'\n')


if __name__=='__main__':main()
