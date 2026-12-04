"""After full calibration, build matching CMC on free GPUs with a RAM reserve, then run pilots."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from factorial_common import *


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--gpus',nargs='+',type=int,required=True)
 a=ap.parse_args();stage=a.stage.resolve();project=Path('/homeC/wujiaheng/masquant-repro');py=project/'.venv-fa312/bin/python';locks=stage.parent/'masquant-full-groups-20261201'
 def status(phase,**kw):save(stage/'postprocess-status.json',{'phase':phase,'time':time.strftime('%F %T'),**kw})
 def acquire(minimum):
  for gpu in a.gpus:
   handle=(locks/f'gpu-{gpu}.lock').open('a')
   try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:handle.close();continue
   prefix=['nvidia-smi','-i',str(gpu)]
   clients=subprocess.check_output(prefix+['--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
   free=int(subprocess.check_output(prefix+['--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
   if clients or free<minimum:handle.close();continue
   return gpu,handle
  return None
 with (stage/'postprocess.lock').open('a') as controller:
  fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   while not (stage/'full-done.json').exists():
    require(not (stage/'queue-failure.json').exists(),'Calibration failed; preserved logs require review')
    status('waiting for full verified calibration');time.sleep(15)
   profile,reg,trained=verify_training(stage,project)
   if not (stage/'factorial-cmc-done.json').exists():
    resources=None;slot=None
    while resources is None:
     available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
     for index in range(4 if available >= 40*2**30 else 2):
      candidate=(locks/f'dec04-cmc-slot-{index}.lock').open('a')
      try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
      except BlockingIOError:candidate.close();continue
      slot=candidate;break
     if slot:
      resources=acquire(22000)
      if not resources:slot.close();slot=None
     if not resources:status('waiting for CMC RAM slot and clear GPU');time.sleep(10)
    gpu,lease=resources
    try:
     cmd=[str(py),'-u',str(stage/'build_factorial_cmc.py'),'--stage',str(stage),'--root',str(project),'--gpu',str(gpu),'--lease-fd',str(lease.fileno())]
     status('building fresh author whitening and CMC',gpu=gpu)
     env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TMPDIR=str(stage/'tmp'),OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
     with (stage/'cmc-build.log').open('x') as log:subprocess.run(cmd,cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(controller.fileno(),lease.fileno(),slot.fileno()),check=True)
    finally:lease.close();slot.close()
   ranks=(.2,) if profile['activation_bits']==8 else (.2,.05)
   for ratio in ranks:
    name='pilot-r02' if ratio==.2 else 'pilot-r005';out=stage/name
    if (out/'factorial-eval-done.json').exists():continue
    require(not out.exists(),'Preserve incomplete evaluation for review')
    resources=None
    while resources is None:
     resources=acquire(15300)
     if not resources:status('waiting for pilot GPU',pilot=name);time.sleep(10)
    gpu,lease=resources
    try:
     cmd=[str(py),'-u',str(stage/'eval_factorial128.py'),'--stage',str(stage),'--root',str(project),'--rank',str(ratio),'--output',str(out),'--gpu-cap-mib','12800']
     env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TMPDIR=str(stage/'tmp'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTORCH_ALLOC_CONF='expandable_segments:True')
     status('fixed128 evaluation',pilot=name,gpu=gpu)
     with (stage/(name+'.log')).open('x') as log:subprocess.run(cmd,cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(controller.fileno(),lease.fileno()),check=True)
    finally:lease.close()
   summary={('r02' if ratio==.2 else 'r005'):read(stage/('pilot-r02' if ratio==.2 else 'pilot-r005')/'factorial-eval-done.json') for ratio in ranks}
   save(stage/'factorial-pilots.json',summary);status('pilots complete; paired analysis pending')
  except Exception as e:save(stage/'postprocess-failure.json',{'error':repr(e),'time':time.strftime('%F %T')});raise


if __name__=='__main__':main()
