import torch,sys,textwrap,json
from pathlib import Path
root=Path('/homeC/wujiaheng/masquant-repro')
sys.path[:0]=[str(root),str(root/'author/masquant')]
from quantize.quantizer import UniformAffineQuantizer
from group_a4 import grouped
from types import MethodType
torch.manual_seed(2)
src=Path('scale17b.py').read_text()
exec(textwrap.dedent(src[src.index('    counts='):src.index('    for j,m in enumerate(modules)')]).replace('"cuda"','"cpu"'))
arm=json.load(open('../phase128-draw1-seed3/registered.json'))['arms']['mean']
mapping=torch.load(arm['mapping'],map_location='cpu',weights_only=True)['mappings']
def bind(q,perm):
 original=q.forward
 def forward(self,x):
    return grouped(x,original,perm,64,inverse=perm.argsort())
 q.forward=MethodType(forward,q)
for j,(name,order) in enumerate(mapping.items()):
 perm=order['text']
 q=UniformAffineQuantizer(n_bits=4,symmetric=True,dynamic_method='per_token')
 bind(q,perm)
 m=torch.nn.Module();m.act_quantizer=q;m.q_weight=torch.empty(0)
 orders={id(m):perm}
 attach(j,m)
 x=torch.randn(1,6,len(perm),dtype=torch.bfloat16)
 y=q(x);assert torch.equal(y,q(x))
 z=q(x)
 assert torch.equal(z[:,:-1],y[:,:-1]) and counts[j]==1
 assert errors[1]<=errors[0]
assert sum(counts)==252
print(len(mapping),errors.tolist())
