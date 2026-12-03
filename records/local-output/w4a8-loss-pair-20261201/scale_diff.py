from pathlib import Path
import json, torch
w=Path(__file__).parent
train=[Path.home()/'masquant-repro/results/w4a8-work/training',w/'training']
s=[torch.load(next(p.glob('*/mas_parameters.pth')),map_location='cpu',weights_only=True) for p in train]
assert set(s[0])==set(s[1])==set(range(36))
rows=[]
for l in sorted(s[0]):
    assert set(s[0][l])==set(s[1][l])
    for k in s[0][l]:
        a,b=(g[l][k].double() for g in s)
        assert a.shape==b.shape and torch.isfinite(b).all()
        rows.append(dict(layer=l,name=k,n=a.numel(),unequal=int((a!=b).sum()),relative_l2=float((a-b).norm() / a.norm().clamp_min(1e-14))))
o=dict(tensors=len(rows),changed=sum(r['unequal']>0 for r in rows),elements=sum(r['n'] for r in rows),unequal=sum(r['unequal'] for r in rows))
(w/'scale_diff.json').write_text(json.dumps({'summary':o,'rows':rows},indent=2))
print(o)
