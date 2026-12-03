"""Fixed signed global orthogonal transform; no learned parameters."""
import math
import torch
from rotation_probe import rotate,signs_for
_DCT={}
def dct43(device,dtype):
 key=(str(device),dtype)
 if key not in _DCT:
  # C[k,n] orthonormal DCT-II, rows are frequencies.
  k=torch.arange(43,dtype=torch.float64,device=device)[:,None]
  n=torch.arange(43,dtype=torch.float64,device=device)[None,:]
  c=torch.cos(math.pi*(n+.5)*k/43)*math.sqrt(2/43)
  c[0]/=math.sqrt(2)
  _DCT[key]=c.to(dtype)
 return _DCT[key]

def global_transform(x,signs,output_dtype=None):
 dtype=output_dtype or x.dtype
 work_dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
 z=x.to(work_dtype);s=signs.to(device=x.device,dtype=work_dtype)
 if x.shape[-1]==2048:
  y=rotate(z,s,2048)
 elif x.shape[-1]==11008:
  # Signed x, then H256 within each row; DCT mixes all43 blocks.
  y=rotate(z,s,256).reshape(*z.shape[:-1],43,256)
  y=torch.matmul(y.transpose(-2,-1),dct43(z.device,work_dtype).T).transpose(-2,-1).reshape_as(z)
 else:raise ValueError('Only Qwen2.5-VL-3B input dimensions2048/11008 supported')
 return y.to(dtype)

def cpu_test():
 torch.set_num_threads(2);torch.manual_seed(2);rows=[]
 for dim in (2048,11008):
  x=torch.randn(3,dim,dtype=torch.float64);w=torch.randn(7,dim,dtype=torch.float64)
  signs=signs_for(dim,2,'cpu',torch.float64)
  ref=x@w.T;got=global_transform(x,signs)@global_transform(w,signs).T
  torch.testing.assert_close(got,ref,rtol=1e-10,atol=1e-10)
  torch.testing.assert_close(global_transform(x,signs).norm(dim=-1),x.norm(dim=-1),rtol=1e-12,atol=1e-12)
  assert torch.equal(global_transform(torch.zeros_like(x),signs),torch.zeros_like(x))
  xb=x.bfloat16();wb=w.bfloat16();r=xb@wb.T;g=global_transform(xb,signs)@global_transform(wb,signs).T
  rel=float((g.float()-r.float()).norm()/r.float().norm())
  rows.append({'dimension':dim,'fp64_equivalence':True,'norm_preserved':True,'zero_exact':True,'bf16_sample_relative_error':rel})
 c=dct43(torch.device('cpu'),torch.float64);torch.testing.assert_close(c@c.T,torch.eye(43,dtype=torch.float64),rtol=1e-12,atol=1e-12)
 return rows
if __name__=='__main__':
 import json;print(json.dumps(cpu_test(),indent=2))
