"""Fixed group64 activation controls; author weight quantization/CMC untouched."""
import json,types
from pathlib import Path
import torch

def grouped(x,quantizer,perm=None,group=64,bits=4,inverse=None):
 if x.shape[-1]%group:raise ValueError('input dimension not divisible by group')
 if perm is None:
  if bits>=16:return x
  return quantizer(x.reshape(*x.shape[:-1],-1,group)).reshape_as(x)
 perm=perm.to(x.device)
 assert perm.numel()==x.shape[-1]
 z=x.index_select(-1,perm)
 if bits<16:z=quantizer(z.reshape(*z.shape[:-1],-1,group)).reshape_as(z)
 if inverse is None:inverse=torch.argsort(perm)
 return z.index_select(-1,inverse)

class EnergyCollector:
 """Each nonzero token normalized by its own mean-square; each sample equal."""
 def __init__(self):self.sums={};self.counts={}
 def update(self,name,modality,x):
  rows=x.detach().reshape(-1,x.shape[-1]).float()
  rows=rows[rows.abs().amax(-1)>0]
  if not len(rows):return
  energy=rows.square();score=(energy/energy.mean(-1,keepdim=True).clamp_min(1e-20)).mean(0).double().cpu()
  key=name+':'+modality
  self.sums[key]=self.sums.get(key,torch.zeros_like(score))+score
  self.counts[key]=self.counts.get(key,0)+1
 def finalize(self,names):
  result={}
  for name,dim in names:
   t=self.sums.get(name+':text');v=self.sums.get(name+':image')
   if t is None and v is None:raise RuntimeError('No observed activation: '+name)
   if t is not None:t=t/self.counts[name+':text']
   if v is not None:v=v/self.counts[name+':image']
   fallback=[]
   if t is None:t=v.clone();fallback.append('text uses observed image')
   if v is None:v=t.clone();fallback.append('image uses observed text; author down_proj has no image branch')
   shared=(t+v)/2
   result[name]={'text':torch.argsort(t,descending=True,stable=True),'image':torch.argsort(v,descending=True,stable=True),'shared':torch.argsort(shared,descending=True,stable=True),'text_energy':t,'image_energy':v,'fallback':fallback,'text_samples':self.counts.get(name+':text',0),'image_samples':self.counts.get(name+':image',0)}
  return result

def install(model,variant,mappings=None):
 """Fresh-process only. Preserves author three quantizer calls and CMC input."""
 from quantize.int_linear import QuantLinear
 if variant not in ('per-token','group64','shared','modal'):raise ValueError(variant)
 modules=[(n,m) for n,m in model.named_modules() if isinstance(m,QuantLinear)]
 assert len(modules)==252
 for name,m in modules:
  assert m.act_quantizer.n_bits==4 and m.weight_quantizer.n_bits==4
  q=m.act_quantizer
  if q._forward_pre_hooks:raise RuntimeError('Do not combine with clipping hooks')
  phase=[0];original=q.forward
  def start(module,args,phase=phase):phase[0]=0
  def finish(module,args,out,phase=phase):assert phase[0]==3
  m.register_forward_pre_hook(start);m.register_forward_hook(finish)
  perms={}
  if variant in ('shared','modal'):
   for key in (('shared',) if variant=='shared' else ('text','image')):
    p=mappings[name][key].to(m.weight.device)
    assert torch.equal(torch.sort(p).values,torch.arange(m.in_features,device=p.device))
    perms[key]=(p,torch.argsort(p))
  def forward(self,x,phase=phase,original=original,perms=perms):
   p=phase[0];phase[0]+=1;assert p<3
   if variant=='per-token':return original(x)
   key='shared' if variant=='shared' or p==0 else ('image' if p==1 else 'text')
   pair=perms.get(key)
   return grouped(x,original,pair[0] if pair else None,64,inverse=pair[1] if pair else None)
  q.forward=types.MethodType(forward,q)
 return modules

def cpu_test(author):
 import sys;sys.path.insert(0,str(author))
 from quantize.quantizer import UniformAffineQuantizer
 q=UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method='per_token')
 torch.manual_seed(2);x=torch.randn(2,3,128,dtype=torch.bfloat16);x[0,0]=0
 identity=torch.arange(128);perm=torch.randperm(128)
 assert torch.equal(grouped(x,q,identity),grouped(x,q))
 assert torch.equal(grouped(x,q,perm,bits=16),x)
 assert torch.equal(grouped(x,q,identity)[0,0],torch.zeros_like(x[0,0]))
 assert grouped(x,q,perm).shape==x.shape
 torch.testing.assert_close(grouped(x,q),q(x.reshape(2,3,2,64)).reshape_as(x),rtol=0,atol=0)
 return {'identity_equals_contiguous':True,'unquantized_inverse_exact':True,'zero_row_exact':True,'shape_preserved':True,'author_group_quant_exact':True}
