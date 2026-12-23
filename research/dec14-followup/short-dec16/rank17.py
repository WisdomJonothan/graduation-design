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
assert n in (128,1000) and ids==sorted(set(ids))
for key in ['scales','cmc','mapping']:assert budget.sha256(Path(arm[key]))==arm[key+'_sha256']
original=formal.evaluate_model
def traced(model_path,model,out,limit):
    assert limit==n==128
    from quantize.int_linear import QuantLinear
    modules=[m for m in model.modules() if isinstance(m,QuantLinear)]
    assert len(modules)==252
    import torch
    mapping=torch.load(arm['mapping'],map_location='cpu',weights_only=True)['mappings']
    orders={id(m):mapping[name]['text'] for name,m in model.named_modules() if isinstance(m,QuantLinear)}
    assert len(orders)==len(mapping)==252
    counts=[0]*252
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
                picked=candidates.gather(0,choice[None,:,None].expand(1,-1,64))[0]
                y[0,-1].copy_(picked.flatten().index_select(0,inv))
                errors.add_(torch.stack([err[0].sum(),best.sum(),(choice!=0).sum()]))
                counts[j]+=1
            return y
        m.register_forward_pre_hook(reset)
        m.act_quantizer.register_forward_hook(replace)
    for j,m in enumerate(modules):attach(j,m)
    from rank_features import setup
    from short_inputs import short_inputs
    extract=setup(model)
    root=Path(__file__).resolve().parent
    draw=a.work.name.split('-')[0]
    data=torch.load(json.loads((root.parent/'experiment-2-inputs.json').read_text())['sources'][draw]['path'],map_location='cpu',weights_only=False)
    rows=[]
    with torch.inference_mode(), (out/'features.jsonl').open('x') as f:
        for i in range(128):
            ref=torch.load(root/f'{draw}-{i:03d}.pt',map_location='cpu',weights_only=True)
            batch={k:v.cuda() for k,v in short_inputs(data[i],i).items()}
            assert torch.equal(batch['input_ids'].cpu(),ref['prompt'])
            gen=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=1,use_cache=True,return_dict_in_generate=True,output_logits=True,repetition_penalty=1.,temperature=None,top_p=None,top_k=None)
            ix,s=extract(gen.logits[0][0])
            assert ix[0]==gen.sequences[0,-1] and torch.isfinite(s).all()
            teacher=dict(zip(ref['top_ids'][0].tolist(),ref['top_probs'][0].tolist()))
            row=dict(index=i,ids=ix.tolist(),scores=s.tolist(),gold=ref['answer'][0].item(),probs=[teacher.get(k,0.) for k in ix.tolist()])
            rows.append(row)
            print(json.dumps(row),file=f,flush=True)
    assert counts==[128]*252
    result=dict(n=len(rows),top1=sum(r['ids'][0]==r['gold'] for r in rows),top2=sum(r['gold'] in r['ids'][:2] for r in rows),top8=sum(r['gold'] in r['ids'] for r in rows))
    (out/'diagnostic-summary.json').write_text(json.dumps(result))
    print(result,flush=True)
    raise Finished

class Finished(Exception):pass
argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib','12800']
try:
    with patch.object(formal,'evaluate_model',traced),patch.object(sys,'argv',argv):budget.main()
except Finished:pass
