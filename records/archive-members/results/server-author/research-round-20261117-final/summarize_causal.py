from pathlib import Path
import json
from statistics import median
root=Path('results')
out={}
for variant,folder in [('a4-with-a8-calibration','w4a4-causal-probes'),('w4a4','w4a4-diagnosis16'),('a4-layer1-oproj-a16','w4a4-causal-probes'),('a4-layer1-all-a16','w4a4-causal-probes'),('a4-layer1-oproj-a6','w4a4-causal-probes'),('a4-layer1-oproj-a8','w4a4-causal-probes')]:
    ds=[json.loads(p.read_text()) for p in (root/folder).glob(variant+'-sample-*.json')]
    rows={}
    for l in range(36):
        for m in ('vision','text'):
            a=[r for d in ds for r in d['layers'] if r['layer']==l and r['modality']==m]
            if a: rows[f'{l}:{m}']={k:median(r[k] for r in a) for k in ('relative_rmse','cosine')}
    out[variant]={'samples':len(ds),'layers':rows}
(root/'w4a4-causal-probes/summary.json').write_text(json.dumps(out,indent=2))
for v,d in out.items(): print(v,d['samples'],{k:round(r['relative_rmse'],4) for k,r in d['layers'].items() if k in ('1:vision','2:vision','7:vision','35:vision','35:text')})
