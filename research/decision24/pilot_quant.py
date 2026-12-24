import argparse,json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path('/homeC/wujiaheng/masquant-repro');BASE=Path('/homeB/wujiaheng')
sys.path[:0]=[str(BASE/x) for x in ['masquant-equal-a4-20261203','masquant-train-group64-20261203','masquant-budget-20261202','masquant-stream-infer-20261201']]+[str(ROOT),str(ROOT/'author/masquant')]
import eval_budget as budget
import eval_train_contiguous64_128 as control
import textvqa_by_manifest as formal
ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--arm',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
spec=json.loads((a.work/'registered.json').read_text());arm=spec['arms'][a.arm];plan=a.work/'plan.json';manifest=json.loads(plan.read_text());ids=manifest['original_doc_ids'];n=len(ids)
assert n in (5,498,499,500) and ids==sorted(set(ids))
for key in ['scales','cmc','mapping']:assert budget.sha256(Path(arm[key]))==arm[key+'_sha256']
original=formal.evaluate_model
def traced(model_path,model,out,limit):
    assert limit==n in (5,498,499,500)
    from quantize.int_linear import QuantLinear
    modules=[m for m in model.modules() if isinstance(m,QuantLinear)]
    assert len(modules)==252
    import torch
    mapping=torch.load(arm['mapping'],map_location='cpu',weights_only=True)['mappings']
    orders={id(m):mapping[name]['text'] for name,m in model.named_modules() if isinstance(m,QuantLinear)}
    assert len(orders)==len(mapping)==252
    counts=[0]*252
    metric21=torch.zeros((n,252,4),device="cuda",dtype=torch.float32)
    gate21=True;threshold=[1.];current=[0]
    ratios=torch.tensor([1.,0.97,0.94,0.9,0.85,0.80,1.03,1.06],device="cuda",dtype=torch.bfloat16)[:,None,None]
    errors=torch.zeros(3,device="cuda",dtype=torch.float64)
    def attach(j,m):
        phase=[0]
        q=m.act_quantizer
        assert q.n_bits==4 and q.symmetric
        perm=orders[id(m)].to(m.q_weight.device)
        inv=perm.argsort()
        def reset(*args):phase[0]=0
        def replace(q,args,y):
            phase[0]+=1
            x=args[0]
            if phase[0]==3 and x.shape[1]>1:
                assert x.ndim==3 and x.shape==y.shape and x.shape[0]==1
                z=x[0,-1].index_select(0,perm).view(-1,64)
                old=y[0,-1].index_select(0,perm).view(-1,64)
                scale=q.scale.reshape(-1,z.shape[0],1)[-1]
                zero=None if q.round_zero_point is None else q.round_zero_point.reshape(-1,z.shape[0],1)[-1]
                candidates=q.fake_quant(z.unsqueeze(0),(scale*ratios).clamp(1e-5,1e4),zero)
                if counts[j]==0:assert torch.equal(old,candidates[0])
                err=(candidates.float()-z.float()).square().sum(-1)
                best,choice=err.min(0)
                if gate21:
                    choice=torch.where(best<(1-threshold[0])*err[0],choice,0)
                    best=torch.where(choice!=0,best,err[0])
                metric21[current[0],j]=torch.stack([err[0].sum(),best.sum(),z.float().square().sum(),(choice!=0).sum().float()])
                picked=candidates.gather(0,choice[None,:,None].expand(1,-1,64))[0]
                y[0,-1].copy_(picked.flatten().index_select(0,inv))
                errors.add_(torch.stack([err[0].sum(),best.sum(),(choice!=0).sum()]))
                counts[j]+=1
            return y
        m.register_forward_pre_hook(reset)
        m.act_quantizer.register_forward_hook(replace)
    for j,m in enumerate(modules):attach(j,m)
    from pilot import collect
    collect(model,'q',threshold,counts)
    raise Complete()
class Complete(Exception):pass
argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib',str(arm['parts'][a.work.name.replace('input-','textvqa-')]['cap_mib'])]
try:
    with patch.object(formal,'evaluate_model',traced),patch.object(sys,'argv',argv):budget.main()
except Complete:pass
assert (Path(__file__).resolve().parent/'q0.2.pt').is_file()
