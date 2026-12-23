import torch
def spans(ids):
    i=ids.index(151655)
    j=ids.index(151653,i)
    k=ids.index(151645,j)
    assert ids[i:j]==[151655]*(j-i) and k>j+1 and ids.count(151655)==j-i
    return i,j,k
def direction(x,scale,order,span):
    i,j,k=span
    assert x.ndim==3 and x.shape[0]==1 and x.shape[1]>k
    gap=x[0,i:j].mean(0,dtype=torch.float32)-x[0,j+1:k].mean(0,dtype=torch.float32)
    z=(gap/scale.float().flatten()).index_select(0,order).view(-1,64)
    return torch.nn.functional.normalize(z,dim=-1,eps=1e-8)
def choose(candidates,z,u,mode):
    if mode=='shift':u=u.roll(17,dims=-1)
    delta=candidates.float()-z.float()
    err=delta.square().sum(-1)
    projected=(delta*u[None]).sum(-1).square()
    least,idx=err.min(0)
    score=(err+8*projected).masked_fill(err>1.1*least[None],float('inf'))
    choice=score.argmin(0)
    def pick(a,b):return a.gather(0,b[None])[0]
    chosen=pick(err,choice)
    stats=torch.stack([least.sum(),chosen.sum(),pick(projected,idx).sum(),pick(projected,choice).sum(),(choice!=idx).sum()])
    return choice,stats
