import torch,sys,textwrap
from pathlib import Path
root=Path('/homeC/wujiaheng/masquant-repro')
sys.path[:0]=[str(root),str(root/'author/masquant')]
from quantize.quantizer import UniformAffineQuantizer
from group_a4 import grouped
from types import SimpleNamespace,MethodType
torch.manual_seed(2)
src=Path('scale17.py').read_text()
exec(textwrap.dedent(src[src.index('    counts='):src.index('    for j,m in enumerate(modules)')]).replace('"cuda"','"cpu"'))
for j,n in enumerate((2048,11008)):
 perm=torch.randperm(n);inv=perm.argsort()
 q=UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method='per_token')
 def forward(self,x,original=q.forward,perms={'text':(perm,inv)}):
    return grouped(x,original,perm,64,inverse=inv)
 q.forward=MethodType(forward,q)
 m=torch.nn.Module();m.act_quantizer=q
 attach(j,m)
 x=torch.randn(1,6,n,dtype=torch.bfloat16)
 y=q(x);assert torch.equal(y,q(x))
 z=q(x)
 assert torch.equal(z[:,:-1],y[:,:-1]) and counts[j]==1
 assert errors[1]<=errors[0] and errors[2]>0
 print(n,errors.tolist())
