import fcntl,subprocess,os,json,time
from pathlib import Path
s=Path(__file__).resolve().parent;p=Path('/homeC/wujiaheng/masquant-repro')
with open('/homeB/wujiaheng/masquant-full-groups-20261201/gpu-0.lock','a') as lease:
 fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HOME=str(p/'.hf'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TMPDIR=str(s/'tmp'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTORCH_ALLOC_CONF='expandable_segments:True')
 cmd=[str(p/'.venv-fa312/bin/python'),'-u',str(s/'probe_loss_normalization_block0.py'),'--root',str(p),'--stage',str(s),'--gpu-cap-mib','8192']
 (s/'launch.json').write_text(json.dumps({'gpu':0,'command':cmd,'time':time.strftime('%F %T')}))
 with open(s/'probe.log','x') as log:rc=subprocess.run(cmd,cwd=s,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),)).returncode
 (s/'exit.json').write_text(json.dumps({'returncode':rc,'time':time.strftime('%F %T')}))
