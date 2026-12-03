import sys,json,hashlib,runpy,importlib,copy,os,types
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'author/masquant'))
MODE=os.environ['RANGE_GRAD_MODE']
OUT=ROOT/f'results/a4-range-gradient16-{MODE}-20261118'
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
 if MODE == 'detached':
  original=m.act_quantizer.fake_quant
  def detached_quant(self,x,scale,round_zero_point):
   return original(x,scale.detach(),round_zero_point.detach() if round_zero_point is not None else None)
  m.act_quantizer.fake_quant=types.MethodType(detached_quant,m.act_quantizer)
 def observe(module,args,result):
  with torch.no_grad():
   x=args[0];masks=args[1];image=masks[1][...,0]
   s=module.vision_smooth_scale
   xq=module.act_quantizer(x[image]/(s+1e-5))
   wq=module.weight_quantizer(module.weight*s)
   zero=(wq==0).all(0)
   z=x[image]/(s+1e-5);pre=x[image]/(before['self_attn.o_proj.vision_smooth_scale']+1e-5)
   step=z.abs().amax(-1)/7
   support_extra={'scale1430_pretruncate':float(before['self_attn.o_proj.vision_smooth_scale'][1430]),'raw_activation1430_absmax':float(x[image][:,1430].abs().max()),'scaled_absmax_before_trunc_median':float(pre.abs().amax(-1).float().median()),'scaled_absmax_after_trunc_median':float(z.abs().amax(-1).float().median()),'step_after_trunc_min':float(step.min()),'step_after_trunc_max':float(step.max()),'step_below_1e5_fraction':float((step<1e-5).float().mean()),'step_above_1e4_fraction':float((step>1e4).float().mean())}
   support_channel={"scale1430":float(s[1430]),"activation_absmax_channel1430_fraction":float(((x[image]/(s+1e-5)).abs().argmax(-1)==1430).float().mean())}
   target=torch.nn.functional.linear(x[image],module.weight,module.bias)
   support.clear();support.update(support_channel);support.update(support_extra);support.update({'image_tokens':int(image.sum()),'activation_zero_fraction':float((xq==0).float().mean()),'allzero_weight_columns':int(zero.sum()),'effective_nonzero_products':int(((xq!=0)&~zero).sum()),'image_output':stats(result[image]),'local_relative_rmse':float((result[image].float()-target.float()).norm()/target.float().norm()),'scale_posttruncate':stats(s),'scale_pretruncate_absmin':float(before['self_attn.o_proj.vision_smooth_scale'].abs().min()),'scale_posttruncate_absmin':float(s.abs().min())})
 m.register_forward_hook(observe)
def inspect(loss,block,j,text_part,vision_part,quant_out):
 s=block.self_attn.o_proj.vision_smooth_scale
 parts={}
 for name,value in [('text',text_part),('weighted_vision',vision_part)]:
  g,=torch.autograd.grad(value,s,retain_graph=True,allow_unused=True)
  parts[name]={'loss':float(value.detach()),'gradient':g.detach().float().cpu().tolist() if g is not None else None}
 loss.backward()
 r={'sample_index':j,'block_loss':float(loss.detach()),'parts':parts,'support':dict(support),'gradients':{n:stats(p.grad) for n,p in block.named_parameters() if 'smooth_scale' in n},'optimizer_steps':0,'quant_out_sha256':hashlib.sha256(quant_out.detach().float().cpu().numpy().tobytes()).hexdigest()}
 r['vision_oproj_gradient_channels']=s.grad.detach().float().cpu().tolist()
 before_truncated=before['self_attn.o_proj.vision_smooth_scale'].clone()
 from quantize.utils import truncate_number
 r['scale_unchanged_after_expected_truncation']=torch.equal(s.detach(),truncate_number(before_truncated))
 rows.append(r)
 (OUT/'samples.json').write_text(json.dumps(rows,indent=2))
 print('RANGE_GRAD_SAMPLE',MODE,j,r['block_loss'],r['gradients']['self_attn.o_proj.vision_smooth_scale'],flush=True)
 if j==15:raise ProbeComplete()
mod=importlib.import_module('quantize.masquant')
src=Path(mod.__file__).read_text()
src=src.replace("            reuse_scale(qlayer, args)","            pass # preserve all saved scales for strict checkpoint diagnostic")
src=src.replace('            max_epochs = args.epochs','            if i == 1: install(qlayer)\n            max_epochs = args.epochs if i == 1 else 0')
needle='                    norm = loss_scaler(loss, optimizer, parameters= get_mas_parameters(qlayer, use_shift))'
assert needle in src
src=src.replace(needle,'                    inspect(loss, qlayer, j, text_diff.sum()/total_mask, vision_diff.sum()/total_mask, quant_out)\n                    norm = None')
mod.__dict__.update(install=install,inspect=inspect)
exec(compile(src,str(OUT/'instrumented_masquant.py'),'exec'),mod.__dict__)
(OUT/'instrumented_masquant.py').write_text(src)
(OUT/'manifest.json').write_text(json.dumps({'scope':'first16 of original128 calibration; original W4A4 resumed; author block loss; no optimizer updates; strict checkpoint: skip resume reuse_scale copying; layer0 saved propagation; layer1 author preforward truncation','source_sha256':hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest(),'args':sys.argv[1:]},indent=2))
try:runpy.run_path(str(ROOT/'author/masquant/main.py'),run_name='__main__')
except ProbeComplete:
 (OUT/'completed.json').write_text(json.dumps({'samples':len(rows),'optimizer_steps':0,'finite_loss':all(torch.isfinite(torch.tensor(r['block_loss'])) for r in rows)},indent=2))
 print('PROBE_COMPLETE',flush=True)
