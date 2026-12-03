"""Optional new-process decode fast path; never modifies author files."""
import json,time,types
from pathlib import Path
import torch
import torch.nn.functional as F

def install(model,group='native',calibration=None):
 from quantize.int_linear import QuantLinear
 if group not in ('native','shared','split'):raise ValueError(group)
 settings={} if group=='native' else json.loads(Path(calibration).read_text())['settings']
 state={'enabled':False,'fallback':False,'mismatches':[],'calls':0,'verified':0}
 modules=[]
 for name,m in model.named_modules():
  if not isinstance(m,QuantLinear):continue
  # Existing phase clipping must NOT be installed first. Other outer hooks stay intact.
  if m.act_quantizer._forward_pre_hooks:raise RuntimeError('Install into fresh model BEFORE clipping hooks')
  assert m.mode=='infer' and m.inference_mode=='split_scales'
  assert all(torch.isfinite(s).all() and (s!=0).all() for s in (m.text_smooth_scale,m.vision_smooth_scale,m.audio_smooth_scale))
  assert all(t is None or torch.isfinite(t).all() for t in (m.Lv,m.Rv,m.La,m.Ra))
  factors=settings.get(name,{})
  ratios=[1.,1.,1.] if group=='native' else ([1.,factors['shared'],factors['shared']] if group=='shared' else [1.,factors['image'],factors['text']])
  phase=[0];old=m.forward
  def start(module,args,phase=phase):phase[0]=0
  def clip(q,args,phase=phase,ratios=ratios):
   index=phase[0];assert index<3;phase[0]+=1
   ratio=ratios[index]
   if ratio!=1:
    z=args[0];lim=z.abs().amax(-1,keepdim=True)*ratio
    return (z.clamp(-lim,lim),)
  def finish(module,args,value,phase=phase):assert phase[0]==3
  m.register_forward_pre_hook(start);m.act_quantizer.register_forward_pre_hook(clip);m.register_forward_hook(finish)
  def forward(self,x,multi_modal_mask=None,old=old,phase=phase,name=name):
   if not state['enabled'] or state['fallback'] or x.shape[1]!=1:return old(x,multi_modal_mask)
   state['calls']+=1
   # Same author text quantizer/GEMM/bias. Skipped phases are structurally zero.
   phase[0]=2
   q=self.act_quantizer((x.to(torch.bfloat16)/self.text_smooth_scale)).to(x.dtype)
   fast=self.fwd_func(q,self.q_weight,bias=self.bias.to(x.dtype) if self.bias is not None else None)
   if state.get('shadow',True):
    phase[0]=0;ref=old(x,multi_modal_mask)
    if not torch.equal(ref,fast):
     state['fallback']=True;state['mismatches'].append({'module':name,'max_abs':float((ref.float()-fast.float()).abs().max())});return ref
    state['verified']+=1
   return fast
  m.forward=types.MethodType(forward,m);modules.append((name,m))
 assert len(modules)==252
 state['modules']=modules
 return state

def validate(model,state,entries,output,max_new_tokens=5):
 """Real image entries from existing calibration cache; greedy prefixes retained."""
 path=Path(output);path.mkdir(parents=True,exist_ok=False)
 report={'group':state.get('group'),'samples':[],'gate':'exact projections and full last-position logits','timings_scope':'paired generate incl prefill; CUDA synchronization, no hooks during timed repeats'}
 handles=[];capture={};logits=[]
 for name,m in state['modules']:
  def hook(mod,args,value,name=name):
   if args[0].shape[1]==1:capture.setdefault(name,[]).append(value.detach().cpu())
  handles.append(m.register_forward_hook(hook))
 def logit_hook(mod,args,value):logits.append(value.logits[:,-1].detach().cpu())
 handles.append(model.register_forward_hook(logit_hook))
 try:
  for idx,entry in enumerate(entries):
   inp={k:v.to('cuda') for k,v in entry.items() if isinstance(v,torch.Tensor)}
   assert 'pixel_values' in inp
   runs=[]
   for enabled in (False,True):
    state['enabled']=enabled;capture={};logits=[]
    with torch.inference_mode():result=model.generate(**inp,max_new_tokens=max_new_tokens,do_sample=False,use_cache=True)
    runs.append((result.cpu(),capture,logits))
   r,f=runs
   equal=torch.equal(r[0],f[0]) and len(r[2])==len(f[2]) and all(torch.equal(x,y) for x,y in zip(r[2],f[2]))
   positions=min((len(v) for v in r[1].values()),default=0)
   equal=equal and positions>=2 and set(r[1])==set(f[1]) and all(len(r[1][n])==len(f[1][n]) and all(torch.equal(x,y) for x,y in zip(r[1][n],f[1][n])) for n in r[1])
   report['samples'].append({'index':idx,'exact':bool(equal),'decode_positions':positions,'generated_tokens':r[0].shape[1]-inp['input_ids'].shape[1]})
   if not equal:state['fallback']=True
 finally:
  for h in handles:h.remove()
 passed=len(report['samples'])>=2 and all(s['exact'] for s in report['samples']) and not state['fallback']
 report['passed']=passed;report['projection_shadow_checks']=state['verified'];report['mismatches']=state['mismatches']
 if passed:
  state['shadow']=False
  inp={k:v.to('cuda') for k,v in entries[0].items() if isinstance(v,torch.Tensor)}
  times={}
  for enabled in (False,True):
   state['enabled']=enabled
   with torch.inference_mode():
    model.generate(**inp,max_new_tokens=max_new_tokens,do_sample=False,use_cache=True)
    torch.cuda.synchronize();t=time.perf_counter()
    for _ in range(3):model.generate(**inp,max_new_tokens=max_new_tokens,do_sample=False,use_cache=True)
    torch.cuda.synchronize();times[str(enabled)]=(time.perf_counter()-t)/3
  report['seconds_per_generate']=times
 state['enabled']=passed;state['fallback']=not passed
 (path/'validation.json').write_text(json.dumps(report,indent=2))
 return report
