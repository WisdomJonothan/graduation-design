"""One real, frozen 3B projection with both image/text masks on a recorded image prompt."""
from pathlib import Path
import copy
import json
import os
import sys
import torch
from safetensors import safe_open

root=Path.home()/"masquant-repro"
author=root/"author/masquant"
sys.path[:0]=[str(root),str(author)]
from group_a4 import grouped
from quantize.int_linear import QuantLinear
from stream_mas import convert_projection,read_cmc
from verify_loader import digest

assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
model=root/"models/Qwen2.5-VL-3B-Instruct"
index=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
def get(key):
    with safe_open(model/index[key],framework="pt") as f:return f.get_tensor(key)
i=3;suffix="self_attn.k_proj";prefix=f"model.layers.{i}."
name=f"model.language_model.layers.{i}.{suffix}"
source=get(prefix+suffix+".weight");bias=get(prefix+suffix+".bias")
base=torch.nn.Linear(source.shape[1],source.shape[0],dtype=torch.bfloat16)
base.weight=torch.nn.Parameter(source,requires_grad=False)
base.bias=torch.nn.Parameter(bias,requires_grad=False)
scalefile,=(root/"results/w4a8-work/training").rglob("mas_parameters.pth")
s=torch.load(scalefile,map_location="cpu",weights_only=True)[i]
ss=[s[suffix+"."+kind+"_smooth_scale"] for kind in ("text","vision","audio")]
fac=read_cmc(root/"results/w4a8-work/cmc-rank02.pt")["vision"][name]
perm=torch.load("/homeB/wujiaheng/masquant-group64-20261201/mapping.pt",map_location="cpu",weights_only=True)["mappings"][name]["shared"]
inv=torch.argsort(perm)
params=dict(n_bits=4,per_channel_axes=[0],symmetric=True,dynamic_method="per_channel",group_size=0,lwc=False,disable_zero_point=False)
act=dict(n_bits=4,per_channel_axes=[],symmetric=True,dynamic_method="per_token")
def make():
    q=QuantLinear(copy.deepcopy(base),params,act,mode="infer")
    q.set_quant_state(True,True)
    original=q.act_quantizer.forward
    q.act_quantizer.forward=lambda x:grouped(x,original,perm,inverse=inv)
    return q
with torch.inference_mode():
    ref,cand=make(),make()
    ref.text_smooth_scale,ref.vision_smooth_scale,ref.audio_smooth_scale=ss
    ref.Lv,ref.Rv=fac["L"].to(ref.weight),fac["R"].to(ref.weight)
    ref.q_weight=ref.weight_quantizer((ref.weight.to(torch.bfloat16)*ss[0]).to(ref.weight.dtype))
    convert_projection(cand,ss,fac)
    xdata=torch.load(root/"results/block3-clean-replay/native-sdpa/block-input-0.pt",map_location="cpu",weights_only=False)
    h=xdata["args"][0]
    scale=get(prefix+"input_layernorm.weight")
    x=scale*(h.float()*torch.rsqrt(h.float().square().mean(-1,keepdim=True)+1e-6)).to(h.dtype)
    masks=xdata["kwargs"]["multi_modal_mask"]
    assert x.shape[-1]==source.shape[-1]
    results={}
    for length,entry,mask in (("prefill",x,masks),("decode_fixture",x[:,-1:],None)):
        a,b=ref(entry,mask),cand(entry,mask)
        assert torch.equal(a,b) and torch.isfinite(a).all()
        results[length]=dict(shape=list(a.shape),hash=digest(a),equal=True)
    assert torch.equal(ref.q_weight,cand.q_weight) and torch.equal(ref.Lv,cand.Lv) and torch.equal(ref.Rv,cand.Rv)
    assert cand.weight.untyped_storage().nbytes()==0 and not torch.cuda.is_initialized()
    output=dict(layer=i,projection=suffix,original_weight_shape=list(source.shape),cmc_rank=fac["L"].shape[-1],
                mapping="frozen A8-scale shared group64 at W4A4",input="native-sdpa block input, sample 0",
                qweight_hash=digest(cand.q_weight),outputs=results)
    (Path(__file__).parent/"real-cpu-check.json").write_text(json.dumps(output,indent=2))
    print(json.dumps(output))
