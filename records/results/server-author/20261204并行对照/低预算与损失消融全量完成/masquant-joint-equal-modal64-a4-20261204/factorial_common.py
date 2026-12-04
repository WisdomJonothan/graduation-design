"""Provenance checks for the four registered Dec-4 calibration arms."""
import hashlib
import json
from pathlib import Path

HISTORICAL=Path('/homeB/wujiaheng/masquant-train-group64-20261203')
MODEL='Qwen2.5-VL-3B-Instruct'
CACHE=f'dataloader_{MODEL}_text-vision_128.cache'
CACHE_SHA='ae7db6a9abae5b97d0150cf1dd28ed157ce39d6a3a7bfcdb36845188c084c48e'
MAP=Path('/homeB/wujiaheng/masquant-group64-20261201/mapping.pt')
MAP_SHA='bfb7e957e77d7289ac10be18878dd0dac8a50ba5e6ddf66e27c6d9ac75148621'
PROFILES={
 'masquant-joint-equal-modal64-a4-20261204':{'activation_bits':4,'order':'modal','loss':'joint_equal','artifact_volume':'homeC'},
 'masquant-train-modal64-20261204':{'activation_bits':4,'order':'modal','loss':'author_half','artifact_volume':'homeB'},
 'masquant-normalized-contig64-a4-20261204':{'activation_bits':4,'order':'contiguous','loss':'modal_mean','artifact_volume':'homeB'},
 'masquant-normalized-modal64-a4-20261204':{'activation_bits':4,'order':'modal','loss':'modal_mean','artifact_volume':'homeC'},
 'masquant-normalized-global-a8-20261204':{'activation_bits':8,'order':'global','loss':'modal_mean','artifact_volume':'homeC'},
}


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def require(ok,msg):
 if not ok:raise ValueError(msg)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,data):
 p=Path(p);t=p.with_suffix('.partial');t.write_text(json.dumps(data,indent=2)+'\n');t.replace(p)


def verify_training(stage,project):
 stage,project=Path(stage).resolve(),Path(project).resolve();profile=PROFILES[stage.name]
 r=read(stage/'training-registered.json');d=read(stage/'full-done.json')
 require(r['project']==str(project) and r['resume'] is None and r['weight_bits']==4 and r['author_group_size_for_weights']==0
         and r['dynamic_activation_bits']==profile['activation_bits'] and r['layers']==36 and r['optimizer_updates_per_layer_scheduled']==256,'Wrong model, initialization or budget')
 require(r['inputs_sha256'][str(project/'author/masquant/cache'/CACHE)]==CACHE_SHA,'Wrong fixed128 cache')
 require(r['activation_group_width']==(None if profile['order']=='global' else 64),'Wrong grouping width')
 if profile['loss']=='author_half':
  require(r['vision_loss_coefficient']==.5 and r['order']=='frozen modal, identical in calibration and inference','Wrong author-loss/modal arm')
 elif profile['loss']=='joint_equal':
  require(r['order']=='modal' and r['loss']=='(Et+Ev)/(dt+dv), native BF16 reductions' and r['vision_loss_coefficient']==1.0,'Wrong joint equal-coefficient control')
  require(len(read(stage/'normalization-smoke.json')['checks'])==4,'Missing independent equal-coefficient smoke checks')
 else:
  require(r['order']==profile['order'] and r['loss']=='0.5*(Et/dt+Ev/dv), native BF16 reductions','Wrong normalized-loss arm')
  require(len(read(stage/'normalization-smoke.json')['checks'])==4,'Missing independent loss smoke checks')
 if profile['order']=='modal':require(r['mapping_sha256']==MAP_SHA and digest(MAP)==MAP_SHA,'Changed frozen modality order')
 argv=r['author_arguments']
 for key,value in [('--epochs','2'),('--nsamples','128'),('--seed','2'),('--batch_size','1'),('--let_lr','0.05'),('--abits',str(profile['activation_bits']))]:
  require(argv[argv.index(key)+1]==value,'Changed calibration option '+key)
 require(d['phase']=='full' and d['verified'] and d['returncode']==0 and d['registration_sha256']==digest(stage/'training-registered.json')
         and d['epoch_records']==72 and d['complete_layers']==36 and d['attempted_steps']==d['actual_adamw_steps']==9216
         and not d['unstable_steps'] and d['scheduled_minus_executed_adamw_steps']==0,'Incomplete or nonfinite full calibration')
 attempt=Path(d['attempt']).resolve();checkpoint=Path(d['checkpoint']).resolve()
 require(attempt.parent==stage/'attempts' and checkpoint.parent.parent==attempt/'training' and digest(checkpoint)==d['checkpoint_sha256'],'Wrong checkpoint provenance')
 obs=read(attempt/'observations.json')
 for key in ('verified','registration_sha256','checkpoint_sha256','attempted_steps','actual_adamw_steps','unstable_steps'):
  require(obs[key]==d[key],'Worker/done disagreement '+key)
 return profile,r,d
