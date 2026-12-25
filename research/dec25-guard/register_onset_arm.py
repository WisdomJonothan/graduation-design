import json, sys, hashlib
from pathlib import Path
base=Path('/homeB/wujiaheng/b0-recovery-1224')
ckpt=Path(sys.argv[1]); cmc=Path(sys.argv[2]); stage=Path(sys.argv[3])
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda: f.read(1<<22), b''): h.update(c)
    return h.hexdigest()
cs=sha(ckpt); ms=sha(cmc)
for i in range(10):
    p=base/f'input-{i}/registered.json'
    if not p.is_file(): continue
    d=json.loads(p.read_text())
    arm=json.loads(json.dumps(d['arms']['mean']))
    arm.update(scope='Onset-weighted calibration arm (identical registration/order/eval to mean arm; only smoothing checkpoint and its CMC differ)',
               calibration_stage=str(stage), scales=str(ckpt), scales_sha256=cs,
               smoothing_sha256=cs, cmc=str(cmc), cmc_sha256=ms)
    d['arms']['onset']=arm
    p.write_text(json.dumps(d, indent=2)+'\n')
    print('registered', p)
