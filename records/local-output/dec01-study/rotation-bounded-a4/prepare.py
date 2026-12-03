"""Freeze a MAS A4 scale bound and adapt the frozen rotation evaluator in isolation."""
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile

import torch


root = Path.home() / "masquant-repro"
work = Path(__file__).resolve().parent
assert torch.get_num_threads() == 6
old_path, = (root/"results/w4a4-work/training").rglob("mas_parameters.pth")
new_path = work/"mas_parameters.pth"
old = torch.load(old_path, map_location="cpu", weights_only=True)
rows = []
for idx, state in old.items():
    for key, s in state.items():
        if not key.endswith((".text_smooth_scale", ".vision_smooth_scale")):
            continue
        assert s.dtype == torch.bfloat16
        mag = s.abs().double()
        assert mag.min() > 0 and torch.isfinite(mag).all()
        m = float(torch.quantile(mag, 0.5))
        lo, hi = m/math.sqrt(7), m*math.sqrt(7)
        # Use the nearest representable BF16 values inside the requested interval.
        lower, upper = torch.tensor([lo,hi],dtype=torch.bfloat16)
        if lower.item() < lo:
            lower = torch.nextafter(lower, torch.full_like(lower,float("inf")))
        if upper.item() > hi:
            upper = torch.nextafter(upper, torch.zeros_like(upper))
        new = s.sign()*s.abs().clamp(lower,upper)
        ratio = new.abs().max().item()/new.abs().min().item()
        assert ratio <= 7 and torch.equal(s.sign(),new.sign())
        rows.append(dict(layer=idx,key=key,median=m,requested=[lo,hi],
                         bf16_inward=[lower.item(),upper.item()],ratio=ratio,
                         old_ratio=float(mag.max()/mag.min()),changed=int((s!=new).sum()),
                         elements=s.numel()))
        state[key] = new
assert len(rows) == 432
torch.save(old,new_path)
print("bounded",len(rows),sum(r["changed"] for r in rows),max(r["ratio"] for r in rows),flush=True)
(work/"scale-audit.json").write_text(json.dumps({"old_path":str(old_path),"rows":rows,"down":"author uses ones",
    "other_scales":"inactive audio and merged entries preserved"}))

src = (root/"rotation_joint.py").read_text()
copyfile(root/"rotation_probe.py",work/"rotation_probe.py")
def change(s, r):
    global src
    assert src.count(s)==1, s
    src = src.replace(s,r)

change("white_scope':'must be supplied from same scale calibration; operator verifies provenance'",
       f"white_scope':'old regularized covariance transported as (T_old diag(s_old/s_new)) R; no new sampling','old_scales_sha':sha({str(old_path)!r}),'bf16_rounding':'inward','prepare_sha':sha(Path(__file__).with_name('prepare.py'))")
change("  count=0",f"  old_scales=torch.load({str(old_path)!r},map_location='cpu',weights_only=True)\n  count=0")
change("    t=rotate(white[name].to(device=device,dtype=torch.float64),signs.double(),a.block)",
"""    old_sv=old_scales[i][suffix+'.vision_smooth_scale'].double()
    ratio=old_sv/sv.double()
    base=white[name].double()
    t=rotate(base*ratio,signs.double(),a.block)
    # Verify the Gram quadratic form using two deterministic vectors and an independently
    # evaluated transpose rotation H D on each test row before applying the old factor.
    g=torch.Generator().manual_seed(i+129)
    probes=torch.randn(2,base.shape[-1],dtype=torch.float64,generator=g)
    rhs=base@((rotate(probes,torch.ones_like(ratio),a.block)*signs.double()*ratio).T)
    lhs=t@probes.T
    resid=float((lhs-rhs).norm()/rhs.norm().clamp_min(1e-30))
    assert resid<1e-10
    with open(work/'whitening-checks.jsonl','a') as log:
     log.write(json.dumps(dict(module=name,fp64_relative_factor_application_error=resid))+'\\n')""")
change("   m.q_weight=quant(rotated", """   if not name.endswith('mlp.down_proj'):
    _,suffix=name.split('.layers.',1); layer_no,suffix=suffix.split('.',1)
    for mode in ('vision','text'):
     live=getattr(m,mode+'_smooth_scale')
     assert torch.equal(live.detach().cpu(),eval_scales[int(layer_no)][suffix+'.'+mode+'_smooth_scale'])
   m.q_weight=quant(rotated""")
change("  model=llm.model.to('cuda').eval();mods=[]", "  eval_scales=torch.load(a.scales,map_location='cpu',weights_only=True)\n  model=llm.model.to('cuda').eval();mods=[]")
(work/"rotation_bounded.py").write_text(src)
compile(src,str(work/"rotation_bounded.py"),"exec")
print("prepared",hashlib.sha256(src.encode()).hexdigest(),flush=True)
