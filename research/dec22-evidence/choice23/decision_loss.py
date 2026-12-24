import torch
def loss(base, student, teacher, tokens, mask, eos, weight, stop_weight):
    # BF16 greedy teacher sequence including final EOS. Align logits before calling.
    assert student.shape == teacher.shape and mask.any()
    def selected(z):
        p=z.float().log_softmax(-1)
        end=torch.logsumexp(p[...,eos],-1)
        return torch.where(torch.isin(tokens,tokens.new_tensor(eos)),end,p.gather(-1,tokens[...,None]).squeeze(-1))
    drop=(selected(teacher.detach())-selected(student)).relu()
    stop=torch.isin(tokens,tokens.new_tensor(eos))
    def avg(m):return (drop*m).sum()/m.sum().clamp_min(1)
    return base+weight*(avg(mask & ~stop)+stop_weight*avg(mask & stop))
if __name__=='__main__':
    x=torch.zeros(1,3,5,requires_grad=True)
    t=torch.tensor([[1,3,0]])
    y=torch.nn.functional.one_hot(t,5).float()*3
    args=(t,torch.tensor([[True,True,False]]),[3,4],1.,1.)
    assert loss(0,y,y,*args)==0
    z=loss(0,x,y,*args);z.backward()
    assert x.grad[0,0,1]<0 and x.grad[0,1,3]<0 and x.grad[0,2].abs().sum()==0
    assert loss(0,x-x.grad,y,*args)<z
    print('CPU gradients, mask, EOS and identity passed')
