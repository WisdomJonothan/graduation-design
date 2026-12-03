"""Standalone fake-W4A4 rotation probe. Does not modify author code."""
import argparse,json,math
from pathlib import Path
import torch

def signs_for(n,seed,device,dtype):
    g=torch.Generator(device='cpu').manual_seed(seed)
    return (torch.randint(0,2,(n,),generator=g)*2-1).to(device=device,dtype=dtype)

def rotate(x,signs,block=128):
    # R = D H; input rows and weight rows both right-multiply R.
    if block<1 or block&(block-1) or x.shape[-1]%block:
        raise ValueError('block must be power of two and divide input dimension')
    y=(x*signs).reshape(*x.shape[:-1],-1,block)
    h=1
    while h<block:
        t=y.reshape(*y.shape[:-1],-1,2,h)
        a,b=t.unbind(-2)
        y=torch.stack((a+b,a-b),dim=-2).reshape_as(y)
        h*=2
    return y.reshape_as(x)/math.sqrt(block)

def quant(x,bits=4):
    if bits>=16:return x
    # Author symmetric per-row/per-token convention: [-7,8] for 4bit.
    hi=2**(bits-1)-1
    step=(x.abs().amax(-1,keepdim=True)/hi).clamp(1e-5,1e4)
    return ((x/step).round()+hi).clamp(0,2**bits-1).sub(hi)*step

def build(weight,st,sv,seed=2,block=128,ratio=.2,white=None,bits=4):
    if (st==0).any() or (sv==0).any():raise ValueError('zero scale')
    signs=signs_for(weight.shape[1],seed,weight.device,weight.dtype)
    text=rotate(weight*st,signs,block)
    vision=rotate(weight*sv,signs,block)
    qw=quant(text,bits)
    delta=(vision-qw).T.double()
    # white must satisfy E[z_rot.T z_rot] ~= white.T @ white.
    t=torch.eye(delta.shape[0],dtype=torch.float64,device=delta.device) if white is None else white.double()
    u,s,vh=torch.linalg.svd(t@delta,full_matrices=False)
    rank=min(min(delta.shape),max(32,int(min(delta.shape)*ratio)))
    l=torch.linalg.solve(t,u[:,:rank]); r=s[:rank,None]*vh[:rank]
    return dict(qweight=qw,signs=signs,L=l.to(weight.dtype),R=r.to(weight.dtype),rank=rank,block=block)

def forward(x,scale,state,vision=False,bias=None,bits=4):
    z=rotate(x/scale,state['signs'],state['block'])
    y=torch.nn.functional.linear(quant(z,bits),state['qweight'],bias)
    if vision:y=y+(z@state['L'])@state['R']
    return y

def selftest():
    torch.manual_seed(11)
    x=torch.randn(2,7,64,dtype=torch.float64)
    w=torch.randn(48,64,dtype=torch.float64)
    s=torch.rand(64,dtype=torch.float64)+.2
    signs=signs_for(64,2,'cpu',torch.float64)
    ref=x@w.T
    got=rotate(x/s,signs,16)@rotate(w*s,signs,16).T
    torch.testing.assert_close(got,ref,atol=1e-10,rtol=1e-10)
    st=s*.8+.1
    state=build(w,st,s,block=16,ratio=1,bits=16)
    torch.testing.assert_close(forward(x,s,state,True,bits=16),ref,atol=1e-9,rtol=1e-9)
    # Exact full-rank compensation cancels weight error, not activation error.
    state=build(w,st,s,block=16,ratio=1,bits=4)
    torch.testing.assert_close(forward(x,s,state,True,bits=16),ref,atol=1e-9,rtol=1e-9)
    return {'equivalence':'passed','device':'cpu','full_rank_delta_control':'passed'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true')
    p.add_argument('--input');p.add_argument('--output');p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=2);p.add_argument('--block',type=int,default=128)
    a=p.parse_args()
    if a.self_test:print(json.dumps(selftest()));raise SystemExit
    if not a.input or not a.output:p.error('--input and --output required')
    dst=Path(a.output)
    if dst.exists():raise FileExistsError(dst)
    # Trusted own tensor artifact only. Required W, st, sv; optional rotated white.
    d=torch.load(a.input,map_location=a.device,weights_only=True)
    state=build(d['W'],d['st'],d['sv'],a.seed,a.block,white=d.get('white_rotated'))
    state['metadata']={'seed':a.seed,'rank_ratio':.2,'fake_quant':True,'weight_bits':4,'activation_bits':4,'whitening':'rotated' if 'white_rotated' in d else 'identity','scope':'single linear prototype; no end-to-end model patch'}
    torch.save(state,dst)
    print(json.dumps(state['metadata']))
