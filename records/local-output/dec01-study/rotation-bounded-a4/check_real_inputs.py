"""Local matched error on layer 3 QKV and four previously recorded native SDPA inputs."""
import json
from pathlib import Path
from statistics import median
import sys

import torch
from safetensors import safe_open

root = Path.home()/"masquant-repro"
work = Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from rotation_joint import rotated
from rotation_probe import quant, signs_for

mp=root/"models/Qwen2.5-VL-3B-Instruct"
mapping=json.loads((mp/"model.safetensors.index.json").read_text())["weight_map"]
epsilon=json.loads((mp/"config.json").read_text())["rms_norm_eps"]
def tensor(key):
    with safe_open(mp/mapping[key],framework="pt") as f:
        return f.get_tensor(key).to(torch.bfloat16)

def error(test,ref):
    return float((test.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-30))

norm_weight=tensor("model.layers.3.input_layernorm.weight")
old_path,=(root/"results/w4a4-work/training").rglob("mas_parameters.pth")
rows=[]
for label,path,folder in (("original",old_path,work.parent/"masquant-rotation-calA4-20261201"),
                         ("bounded",work/"mas_parameters.pth",work)):
    scales=torch.load(path,map_location="cpu",weights_only=True)[3]
    for proj in ("q_proj","k_proj","v_proj"):
        prefix="self_attn."+proj
        name="model.language_model.layers.3."+prefix
        weight=tensor("model.layers.3."+prefix+".weight")
        bias=tensor("model.layers.3."+prefix+".bias")
        signs=signs_for(weight.shape[-1],2,"cpu",weight.dtype)
        st=scales[prefix+".text_smooth_scale"]
        qweight=quant(rotated(weight*st,signs,128))
        cmc=torch.load(folder/(name+".pt"),map_location="cpu",weights_only=True)
        l,r=cmc["L"].to(weight),cmc["R"].to(weight)
        for sid in range(4):
            rec=torch.load(root/f"results/block3-clean-replay/native-sdpa/block-input-{sid}.pt",map_location="cpu",weights_only=False)
            h=rec["args"][0]
            x=norm_weight*(h.float()*torch.rsqrt(h.float().square().mean(-1,keepdim=True)+epsilon)).to(h.dtype)
            masks=rec["kwargs"]["multi_modal_mask"]
            for mode,mask in (("vision",masks[1]),("text",masks[2])):
                mask=mask[0]
                if mask.ndim==2: mask=mask[:,0]
                xx=x[0,mask.bool()]; scale=scales[prefix+"."+mode+"_smooth_scale"]
                target=torch.nn.functional.linear(xx,weight,bias)
                z=rotated(xx/scale,signs,128)
                y=torch.nn.functional.linear(z,rotated(weight*scale,signs,128))+bias
                w4=torch.nn.functional.linear(z,qweight)
                a4=torch.nn.functional.linear(quant(z),qweight)
                if mode=="vision":
                    correction=(z@l)@r
                    w4=w4+correction
                    a4=a4+correction
                values=dict(noquant=error(y,target),w4=error(w4+bias,target),w4a4=error(a4+bias,target))
                assert all(torch.isfinite(torch.tensor(v)) for v in values.values())
                rows.append(dict(scale_policy=label,projection=proj,modality=mode,sample=sid,**values))
summary={}
for row in rows:
    keys=["scale_policy","projection","modality"]
    group=[r for r in rows if all(r[k]==row[k] for k in keys)]
    summary["/".join(row[k] for k in keys)]={k:median(r[k] for r in group) for k in ("noquant","w4","w4a4")}
(work/"replay-summary.json").write_text(json.dumps({"median_over_four_samples":summary,"observations":rows},indent=2))
print(json.dumps(summary,indent=2))
