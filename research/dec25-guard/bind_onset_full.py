"""Bind the onset-calibrated checkpoint to the same fixed permutation / fit protocol
used by the registered 'mean' arm, without refitting any channel order."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

BASE = Path('/homeB/wujiaheng')
MEAN_WORK = BASE / 'masquant-normalized-modal-full-20261204'
STAGE = Path(sys.argv[1])
CKPT = Path(sys.argv[2])
CMC = Path(sys.argv[3])
WORK = BASE / 'masquant-onset-full-20261225'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


spec = json.loads((MEAN_WORK / 'registered.json').read_text())
arm = json.loads(json.dumps(json.loads((BASE / 'b0-recovery-1224/input-0/registered.json').read_text())['arms']['mean']))
old_map = torch.load(arm['mapping'], map_location='cpu', weights_only=True)
old_meta = dict(old_map['metadata'])
ckpt_sha = sha(CKPT)
cmc_sha = sha(CMC)

WORK.mkdir(exist_ok=True)
(WORK / 'fit').mkdir(exist_ok=True)
new_map = {'mappings': old_map['mappings'],
           'metadata': {'scale_sha256': ckpt_sha, 'cmc': str(CMC), 'rebound_without_refitting': True,
                        'ordering_origin_file_sha256': arm['mapping_sha256'],
                        'ordering_origin_metadata': old_meta,
                        'meaning': 'scale_sha256 binds the onset-calibrated checkpoint; channel-order estimates remain the frozen ones'}}
target = WORK / 'fixed-order-bound.pt'
torch.save(new_map, target)
map_sha = sha(target)

old_fit = json.loads((MEAN_WORK / 'fit/widths.json').read_text())
fit = dict(old_fit)
fit.update(scale_sha256=ckpt_sha, mapping_sha256=map_sha,
           scope='Fixed group64-modal; no width fitting and no reordering; onset-calibrated checkpoint bound to frozen permutations')
(WORK / 'fit/widths.json').write_text(json.dumps(fit, indent=2) + '\n')

arm.update(scope='Onset-weighted calibration candidate evaluated with frozen evaluation protocol (same fit/permutation/prompts)',
           runtime_work=str(WORK),
           calibration_stage=str(STAGE), scales=str(CKPT), scales_sha256=ckpt_sha,
           smoothing_sha256=ckpt_sha, cmc=str(CMC), cmc_sha256=cmc_sha,
           mapping=str(target), mapping_sha256=map_sha)
arm.pop('pilot_score_percent', None)
spec['arms'] = {'onset': arm}
(WORK / 'registered.json').write_text(json.dumps(spec, indent=2) + '\n')

for i in range(10):
    p = BASE / f'b0-recovery-1224/input-{i}/registered.json'
    if not p.is_file():
        continue
    d = json.loads(p.read_text())
    newarm = json.loads(json.dumps(d['arms']['mean']))
    for k, v in arm.items():
        newarm[k] = v
    d['arms']['onset'] = newarm
    p.write_text(json.dumps(d, indent=2) + '\n')
    print('registered', p)
print('work', WORK, 'map_sha', map_sha, 'ckpt_sha', ckpt_sha)
