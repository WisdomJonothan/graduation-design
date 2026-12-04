"""Fresh author CMC with the original vision-only teacher for each completed arm."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from factorial_common import *


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--root',type=Path,default=Path('/homeC/wujiaheng/masquant-repro'));ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--lease-fd',type=int)
 a=ap.parse_args();stage,project=a.stage.resolve(),a.root.resolve();profile,registration,done=verify_training(stage,project)
 sys.path.append(str(HISTORICAL))
 import build_train_contiguous64_cmc as core
 from qwen_vl_layout import projection_shapes
 model=project/'models'/MODEL
 for name,expected in registration['inputs_sha256'].items():
  p=Path(name)
  if p.parent==model:require(digest(p)==expected,'Dense teacher changed: '+str(p))
 shapes=projection_shapes(read(model/'config.json'));require(len(shapes)==252,'Wrong projection geometry')
 stats=core.active_scales(Path(done['checkpoint']),shapes)
 save(stage/'active-scale-audit.json',stats)
 require(all(stats[m]['zeros']==stats[m]['nonfinite']==0 for m in ('text','vision')),'Zero/nonfinite active scales: inspect audit')
 artifact=(stage if profile['artifact_volume']=='homeB' else Path('/homeC/wujiaheng/masquant-artifacts-20261204')/stage.name)
 artifact.mkdir(parents=True,exist_ok=True)
 payload=sum(8*k*k for name,(n,k) in shapes.items() if not name.endswith('down_proj'))+4*core.INFER_BYTES['.2']
 require(shutil.disk_usage(artifact).free>payload+16*2**30,'Leave a 16GiB shared-volume reserve')
 marker=stage/'factorial-cmc-done.json';require(not marker.exists(),'Existing CMC preserved; controller should skip it')
 lock=stage.parent/'masquant-full-groups-20261201'/f'gpu-{a.gpu}.lock'
 if a.lease_fd is not None:
  require(Path(os.readlink(f'/proc/self/fd/{a.lease_fd}')).resolve()==lock.resolve(),'Wrong inherited shared GPU lease')
 with (os.fdopen(os.dup(a.lease_fd),'a') if a.lease_fd is not None else lock.open('a')) as lease:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  clients=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
  require(not clients,'GPU has compute clients; retry resource scheduling')
  os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
  cache=project/'author/masquant/cache'/core.VISION_CACHE
  spec={'scope':'Fresh author vision-only white/CMC for registered Dec4 factorial arm','profile':profile,
        'initialization':'Original author BF16 raw input statistics, no learned checkpoint warm start',
        'training_registration_sha256':done['registration_sha256'],'training_done_sha256':digest(stage/'full-done.json'),
        'scales':done['checkpoint'],'scales_sha256':done['checkpoint_sha256'],
        'active_scale_audit':str(stage/'active-scale-audit.json'),'vision_cache':str(cache),'vision_cache_sha256':digest(cache),
        'mother_rank_ratio':.2,'quant_cmc':0,'author_source_sha256':core.source_hashes(project/'author/masquant',registration),
        'build_wrapper_sha256':digest(Path(__file__)),'core_builder_sha256':digest(Path(core.__file__)),
        'runtime_bf16_cmc_bytes':core.INFER_BYTES,'teacher':'Dense BF16 teacher; original image-mask X/Sv Gram, author FP64 SVD',
        'calibration_activation_bits':profile['activation_bits'],
        'quantize_state_in_cmc':'No activation quantization; author core --abits4 argument is inactive because --quantize is absent',
        'projection_count':252,'visual_cmc_count':216,'gpu':a.gpu,'artifact_volume':profile['artifact_volume'],
        'expected_raw_artifact_bytes':payload}
  stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');attempt=artifact/'cmc-attempts'/stamp;attempt.mkdir(parents=True)
  save(stage/'cmc-location.json',{'artifact_root':str(artifact),'attempt':str(attempt),'profile':profile})
  save(attempt/'build-inputs.json',spec)
  core.build(stage,project,attempt,done,shapes,spec)
  (stage/'contiguous64-cmc-done.json').replace(marker)
  print(marker,flush=True)


if __name__=='__main__':main()
