import json,sys
from pathlib import Path
import torch
from safetensors import safe_open
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'author/masquant'))
from quantize.quantizer import UniformAffineQuantizer
from quantize.utils import truncate_number
torch.set_num_threads(2)
out=ROOT/'results/w4a4-author-truncate-audit'
out.mkdir(exist_ok=True)
mp=ROOT/'models/Qwen2.5-VL-3B-Instruct'
key='model.layers.1.self_attn.o_proj.weight'
index=json.loads((mp/'model.safetensors.index.json').read_text())
with safe_open(mp/index['weight_map'][key],framework='pt',device='cpu') as f:
    w=f.get_tensor(key).to(torch.bfloat16)
def error(a,b):
    return float((a.float()-b.float()).square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12))
reports=[]
with torch.inference_mode():
 for bits in (8,6,4):
    p=next((ROOT/f'results/w4a{bits}-work/training').rglob('mas_parameters.pth'))
    params=torch.load(p,map_location='cpu',weights_only=True)[1]
    qw=UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method='per_channel',group_size=0)
    qa=UniformAffineQuantizer(n_bits=bits,symmetric=True,dynamic_method='per_token')
    for modality in ('vision','text'):
        s=truncate_number(params[f'self_attn.o_proj.{modality}_smooth_scale'].to(torch.bfloat16).clone())
        ws=(w*s).to(torch.bfloat16); wq=qw(ws)
        for i in range(16):
            ref=torch.load(ROOT/f'results/w4a4-diagnosis16/reference-{i}.pt',map_location='cpu',weights_only=True)
            d=json.loads((ROOT/f'results/w4a4-diagnosis16/w4a{bits}-sample-{i}.json').read_text())
            positions=torch.tensor(d['selected_positions'])
            # Qwen2.5-VL image token ID verified from model config below.
            config=json.loads((mp/'config.json').read_text())
            mask=ref['input_ids'][0,positions]==config['image_token_id']
            x=ref['input:model.language_model.layers.1.self_attn.o_proj'][mask if modality=='vision' else ~mask]
            target=torch.nn.functional.linear(x,w)
            xs=x/(s+1e-5); xq=qa(xs)
            train=torch.nn.functional.linear(xq,wq)
            noeps=torch.nn.functional.linear(qa(x/s),wq)
            reports.append(dict(bits=bits,modality=modality,sample=i,
                scale_abs_min=float(s.abs().min()),scale_abs_max=float(s.abs().max()),
                scale_negative=int((s<0).sum()),scale_zero=int((s==0).sum()),
                weight_zero_fraction=float((wq==0).float().mean()),
                weight_allzero_rows=int((wq==0).all(-1).sum()),
                activation_zero_fraction=float((xq==0).float().mean()),
                activation_allzero_tokens=int((xq==0).all(-1).sum()),
                train_output_zero_fraction=float((train==0).float().mean()),
                input_absmax_channel_mode=int(torch.mode(xs.abs().argmax(-1)).values),
                max_channel_scale_abs=float(s[xs.abs().argmax(-1)].abs().float().median()),
                weight_allzero_columns=int((wq==0).all(0).sum()),
                active_activation_fraction_on_zero_weight_columns=float(
                    ((xq!=0)&(wq==0).all(0).unsqueeze(0)).sum().float()/(xq!=0).sum().clamp_min(1)),
                effective_nonzero_products=int(((xq!=0)&(~(wq==0).all(0)).unsqueeze(0)).sum()),
                activation_max_to_median=float((xs.abs().amax(-1)/xs.abs().float().median(-1).values.clamp_min(1e-12)).median()),
                train_error=error(train,target),noepsilon_error=error(noeps,target),
                activation_only_error=error(torch.nn.functional.linear(xq,ws),target),
                weight_only_error=error(torch.nn.functional.linear(xs,wq),target),
                unquantized_scaled_error=error(torch.nn.functional.linear(xs,ws),target)))
    print(f'A{bits} complete',flush=True)
(out/'samples.json').write_text(json.dumps(reports,indent=2))
from statistics import median
summary={}
for b in (8,6,4):
 for m in ('vision','text'):
    rs=[r for r in reports if r['bits']==b and r['modality']==m]
    summary[f'A{b}-{m}']={k:median(r[k] for r in rs) for k in rs[0] if k not in ('bits','modality','sample')}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
