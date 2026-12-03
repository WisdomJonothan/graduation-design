import os,fcntl,subprocess,json,time
from pathlib import Path
s=Path(__file__).resolve().parent
p=Path('/homeC/wujiaheng/masquant-repro')
with open('/homeB/wujiaheng/masquant-full-groups-20261201/gpu-1.lock','a') as lease:
 fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 clients=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 assert not clients,clients
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',HF_HOME=str(p/'.hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TMPDIR=str(s/'tmp'),OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTORCH_ALLOC_CONF='expandable_segments:True')
 cmd=[str(p/'.venv-fa312/bin/python'),'-u',str(s/'groupcal_modal128.py'),'order','--stage',str(s),'--training-stage','/homeB/wujiaheng/masquant-train-group64-20261203','--root',str(p),'--gpu-cap-mib','12800']
 (s/'order-launch.json').write_text(json.dumps({'gpu':1,'pid':os.getpid(),'command':cmd,'time':time.strftime('%F %T')}))
 with open(s/'ordering.log','x') as log: rc=subprocess.run(cmd,cwd=s,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),)).returncode
 (s/'order-exit.json').write_text(json.dumps({'returncode':rc,'time':time.strftime('%F %T')}))
