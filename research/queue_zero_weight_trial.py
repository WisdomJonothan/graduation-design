"""Take one free GPU for a fixed diagnostic after the baseline's high-rank endpoint exists."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def main():
 stage=Path('/homeB/wujiaheng/masquant-normalized-modal64-a4-20261204');work=stage.parent/'masquant-factorial-20261204'
 profile={'stage':str(stage),'rank':.2,'output':str(stage/'zero-mask-r02'),'rule':'Mask activation input only for exactly-all-zero deployed W4 columns; all252 projections; no tuning',
          'trigger':'Pre-QA minimum-scale audit and independent real-projection linear identity; not chosen using QA gains','registered_at':time.strftime('%F %T')}
 registration=work/'zero-weight-trial-registered.json'
 assert not registration.exists();registration.write_text(json.dumps(profile,indent=2)+'\n')
 while not (stage/'pilot-r02/factorial-eval-done.json').exists():
  if (stage/'postprocess-failure.json').exists():raise RuntimeError('Review the baseline failure before this extra diagnostic')
  time.sleep(10)
 locks=stage.parent/'masquant-full-groups-20261201';project=Path('/homeC/wujiaheng/masquant-repro')
 while True:
  for gpu in (2,3,0,1):
   lease=(locks/f'gpu-{gpu}.lock').open('a')
   try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:lease.close();continue
   prefix=['nvidia-smi','-i',str(gpu)];clients=subprocess.check_output(prefix+['--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip();free=int(subprocess.check_output(prefix+['--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
   if clients or free<15300:lease.close();continue
   try:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TMPDIR=str(stage/'tmp'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    command=[str(project/'.venv-fa312/bin/python'),'-u',str(stage/'eval_zero_weight_trial.py'),'--stage',str(stage),'--root',str(project),'--rank','.2','--output',str(stage/'zero-mask-r02'),'--gpu-cap-mib','12800']
    with (work/'zero-weight-trial.log').open('x') as log:rc=subprocess.run(command,cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),)).returncode
    (work/'zero-weight-trial-exit.json').write_text(json.dumps({'returncode':rc,'gpu':gpu,'time':time.strftime('%F %T')}));return
   finally:lease.close()
  time.sleep(10)


if __name__=='__main__':main()
