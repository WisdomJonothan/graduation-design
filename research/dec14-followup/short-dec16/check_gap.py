import torch,json
from direction17 import spans,direction,choose
torch.manual_seed(17)
for row in open('verify4-draw1-seed3-author/token_trace.jsonl'):
    spans(json.loads(row)['input_ids'])
for width in (2048,11008):
 x=torch.randn(1,31,width,dtype=torch.bfloat16)
 perm=torch.randperm(width)
 u=direction(x,torch.ones(width),perm,(3,18,25))
 z=x[0,-1,perm].view(-1,64).float()
 r=torch.tensor([1.,.97,.94,.90,.85,.80,1.03,1.06])[:,None,None]*z.abs().amax(-1,keepdim=True)/7
 c=(z/r).round().clamp(-8,7)*r
 for mode in ('aligned','shift'):
    choice,stats=choose(c,z,u,mode)
    assert stats[1]<=1.101*stats[0] and stats[3]<=stats[2]+1e-4
    print(width,mode,stats.tolist())
 assert torch.equal(choose(c,z,0*u,'aligned')[0],(c-z).square().sum(-1).argmin(0))
