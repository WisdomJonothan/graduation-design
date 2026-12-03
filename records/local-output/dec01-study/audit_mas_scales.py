"""Read-only CPU audit across saved MAS checkpoints. Channel counts are per projection."""
import json
from pathlib import Path
import torch

root = Path.home()/"masquant-repro"
study = root/"results/w4a4-clip-20261201"
results = {}
by_layer = {}
for bits in (4,6,8):
    paths = list((root/f"results/w4a{bits}-work/training").rglob("mas_parameters.pth"))
    assert len(paths)==1
    ckpt = torch.load(paths[0],map_location="cpu",weights_only=True)
    rows = []
    for layer,params in sorted(ckpt.items()):
        for key,val in sorted(params.items()):
            if not key.endswith(("vision_smooth_scale","text_smooth_scale")):
                continue
            a = val.detach().float().abs().flatten()
            q = torch.quantile(a,torch.tensor([0,.01,.5,.99,1.0])).tolist()
            assert torch.isfinite(a).all()
            rows.append(dict(layer=layer,parameter=key,n=a.numel(),zero=int((a==0).sum()),
                             below_001=int((a<.01).sum()),below_0001=int((a<.001).sum()),
                             abs_min=q[0],abs_p01=q[1],abs_median=q[2],abs_p99=q[3],abs_max=q[4]))
    by_layer[str(bits)] = rows
    results[str(bits)] = {}
    for mod in ("vision","text"):
        selected = [r for r in rows if r["parameter"].endswith(mod+"_smooth_scale")]
        assert selected
        worst=min(selected,key=lambda r:r["abs_min"])
        results[str(bits)][mod] = dict(rows=len(selected),n=sum(r["n"] for r in selected),
                                      below_001=sum(r["below_001"] for r in selected),
                                      below_0001=sum(r["below_0001"] for r in selected),
                                      zero=sum(r["zero"] for r in selected),worst=worst)
out=dict(summary=results,rows=by_layer,scope="Absolute values of stored smooth-scale channels, before use in inference. Thresholds are descriptive, not proof of task failure.")
(study/"saved-scales-audit.json").write_text(json.dumps(out))
for bits,r in results.items():
    print(bits,[(mod,v["below_001"],v["below_0001"],v["n"],v["worst"]["abs_min"]) for mod,v in r.items()])
