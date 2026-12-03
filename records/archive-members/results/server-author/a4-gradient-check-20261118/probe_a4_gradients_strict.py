import sys,json,hashlib,runpy,importlib,copy
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'author/masquant'))
OUT=ROOT/'results/a4-gradient-strict-20261118'
OUT.mkdir(exist_ok=False)
class ProbeComplete(Exception):pass
rows=[];support={};before={}
def stats(t):
 if t is None:return {'missing':True}
 t=t.detach().float()
 return {'finite':bool(torch.isfinite(t).all()),'nonzero':int((t!=0).sum()),'numel':t.numel(),'norm':float(t.norm()),'absmax':float(t.abs().max())}
def install(block):
 global before
 before={n:p.detach().clone() for n,p in block.named_parameters()}
 m=block.self_attn.o_proj
 def observe(module,args,result):
  with torch.no_grad():
   x=args[0];masks=args[1];image=masks[1][...,0]
   s=module.vision_smooth_scale
   xq=copy.deepcopy(module.act_quantizer)(x[image]/(s+1e-5))
   wq=copy.deepcopy(module.weight_quantizer)(module.weight*s)
   zero=(wq==0).all(0)
   support_channel={"scale1430":float(s[1430]),"activation_absmax_channel1430_fraction":float(((x[image]/(s+1e-5)).abs().argmax(-1)==1430).float().mean())}
   target=torch.nn.functional.linear(x[image],module.weight,module.bias)
   support.clear();support.update(support_channel);support.update({'image_tokens':int(image.sum()),'activation_zero_fraction':float((xq==0).float().mean()),'allzero_weight_columns':int(zero.sum()),'effective_nonzero_products':int(((xq!=0)&~zero).sum()),'image_output':stats(result[image]),'local_relative_rmse':float((result[image].float()-target.float()).norm()/target.float().norm()),'scale_posttruncate':stats(s),'scale_pretruncate_absmin':float(before['self_attn.o_proj.vision_smooth_scale'].abs().min()),'scale_posttruncate_absmin':float(s.abs().min())})
 m.register_forward_hook(observe)
def inspect(loss,block,j):
 loss.backward()
 r={'sample_index':j,'block_loss':float(loss.detach()),'support':dict(support),'gradients':{n:stats(p.grad) for n,p in block.named_parameters() if 'smooth_scale' in n},'optimizer_steps':0}
 s=block.self_attn.o_proj.vision_smooth_scale
 r['vision_oproj_gradient_channels']=s.grad.detach().float().cpu().tolist() if s.grad is not None else None
 rows.append(r)
 (OUT/'samples.json').write_text(json.dumps(rows,indent=2))
 print('GRADIENT_SAMPLE',j,r['block_loss'],r['gradients'].get('self_attn.o_proj.vision_smooth_scale'),flush=True)
 if j==3:raise ProbeComplete()
mod=importlib.import_module('quantize.masquant')
src=Path(mod.__file__).read_text()
src=src.replace("            reuse_scale(qlayer, args)","            pass # preserve all saved scales for strict checkpoint diagnostic")
src=src.replace('            max_epochs = args.epochs','            if i == 1: install(qlayer)\n            max_epochs = args.epochs if i == 1 else 0')
needle='                    norm = loss_scaler(loss, optimizer, parameters= get_mas_parameters(qlayer, use_shift))'
assert needle in src
src=src.replace(needle,'                    inspect(loss, qlayer, j)\n                    norm = None')
mod.__dict__.update(install=install,inspect=inspect)
exec(compile(src,str(OUT/'instrumented_masquant.py'),'exec'),mod.__dict__)
(OUT/'instrumented_masquant.py').write_text(src)
(OUT/'manifest.json').write_text(json.dumps({'scope':'first4 of original128 calibration; original W4A4 resumed; author block loss; no optimizer updates; strict checkpoint: skip resume reuse_scale copying; layer0 saved propagation; layer1 author preforward truncation','source_sha256':hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest(),'args':sys.argv[1:]},indent=2))
try:runpy.run_path(str(ROOT/'author/masquant/main.py'),run_name='__main__')
except ProbeComplete:
 (OUT/'completed.json').write_text(json.dumps({'samples':len(rows),'optimizer_steps':0,'finite_loss':all(torch.isfinite(torch.tensor(r['block_loss'])) for r in rows)},indent=2))
 print('PROBE_COMPLETE',flush=True)
