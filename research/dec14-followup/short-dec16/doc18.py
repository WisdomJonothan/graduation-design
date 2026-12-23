import argparse,json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path('/homeC/wujiaheng/masquant-repro');BASE=Path('/homeB/wujiaheng')
sys.path[:0]=[str(BASE/x) for x in ['masquant-equal-a4-20261203','masquant-train-group64-20261203','masquant-budget-20261202','masquant-stream-infer-20261201']]+[str(ROOT),str(ROOT/'author/masquant')]
import eval_budget as budget
import eval_train_contiguous64_128 as control
helper=Path(__file__).resolve().parents[2]/'docvqa-seed3-226'
sys.path.insert(0,str(helper))
import docvqa_eval as formal
assert Path(formal.__file__).resolve()==helper/'docvqa_eval.py'
data_dir=helper/'data'
ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--arm',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
spec=json.loads((a.work/'registered.json').read_text());arm=spec['arms'][a.arm];plan=a.work/'plan.json';manifest=json.loads(plan.read_text());ids=manifest['original_doc_ids'];n=len(ids)
n=len(json.loads((data_dir/"plan.json").read_text())["question_ids"])
assert n==226 and ids==sorted(set(ids))
for key in ['scales','cmc','mapping']:assert budget.sha256(Path(arm[key]))==arm[key+'_sha256']
original=formal.evaluate_model
variant=a.output.name.split('-')[0].replace('doc','ocr')
gate21=variant=='ocrgate'
if gate21:variant='ocrboth'
assert variant in ('ocrbase','ocrscale','ocrrank','ocrboth')
dynamic=variant in ('ocrscale','ocrboth')
rerank=variant in ('ocrrank','ocrboth')
def traced(model_path,model,out,data):
    assert data==data_dir and n==226
    from quantize.int_linear import QuantLinear
    modules=[m for m in model.modules() if isinstance(m,QuantLinear)]
    assert len(modules)==252
    import torch
    if dynamic:
        mapping=torch.load(arm['mapping'],map_location='cpu',weights_only=True)['mappings']
        orders={id(m):mapping[name]['text'] for name,m in model.named_modules() if isinstance(m,QuantLinear)}
        assert len(orders)==len(mapping)==252
        counts=[0]*252
        metric21=torch.zeros((n,252,4),device='cuda',dtype=torch.float32)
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
                        choice=torch.where(best<0.9*err[0],choice,0)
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
    if rerank:
        from rank_features import setup
        extract=setup(model)
        root=Path(__file__).resolve().parent
        coeff=json.loads((root/'rank17-fit.json').read_text())['pooled']
        decisions=[]
        def adjust(module,args,output):
            if not first[0]:return
            first[0]=False
            logits=output[0,-1]
            ix,s=extract(logits)
            gap=s[:,0]-s[:,1]
            diff=gap[-1]+((gap[:-1]-gap[-1]).clamp(-4,4)*s.new_tensor(coeff)).sum()
            assert torch.isfinite(diff)
            swap=bool((gap[-1]<=1.0)&(diff<0))
            decisions.append(dict(doc_id=current[0],ids=ix[:2].tolist(),margin=float(gap[-1]),adjusted=float(diff),swap=swap))
            return output
        def enforce(input_ids,scores):
            if pending[0]:
                pending[0]=False
                r=decisions[-1]
                assert r['doc_id']==current[0]
                r['post_penalty_top']=int(scores[0].argmax())
                r['requested']=r['swap']
                r['swap']=r['swap'] and r['post_penalty_top']==r['ids'][0]
                if r['swap']:
                    alt=r['ids'][1]
                    assert torch.isfinite(scores[0,alt])
                    scores=scores.clone()
                    scores[0,alt]=torch.nextafter(scores[0].max(),scores.new_tensor(float('inf')))
            return scores
        pending=[False]
        first=[False]
        model.lm_head.register_forward_hook(adjust)
    until=formal.adapter.LMMClass.generate_until;generate=model.generate;current=[None];seen=set()
    def request(adapter,requests):
        assert len(requests)==1 and current[0] is None
        current[0]=int(requests[0].args[3])
        try:return until(adapter,requests)
        finally:current[0]=None
    with (out/'input_tensor_trace.jsonl').open('x') as stream:
        def record(*args,**kwargs):
            i=current[0];assert i is not None and i not in seen and not args
            row={'doc_id':i,'inputs':{k:control.tensor_record(kwargs[k]) for k in control.TENSOR_KEYS}}
            stream.write(json.dumps(row)+'\n');stream.flush();seen.add(i)
            if not rerank:return generate(**kwargs)
            pending[0]=True
            from transformers import LogitsProcessorList
            kwargs['logits_processor']=LogitsProcessorList([*kwargs.get('logits_processor',[]),enforce])
            first[0]=True
            value=generate(**kwargs)
            assert not first[0] and not pending[0]
            return value
        with patch.object(formal.adapter.LMMClass,'generate_until',request),patch.object(model,'generate',record):result=original(model_path,model,out,data)
    assert seen==set(range(n))
    if rerank:
        assert len(decisions)==n
        (out/'decisions.json').write_text(json.dumps(decisions))
    if dynamic:
        assert counts==[n]*252,counts
        import numpy as np
        arr=metric21.cpu().numpy()
        assert np.isfinite(arr).all() and (arr[:,:,1]<=arr[:,:,0]).all()
        np.save(out/'error21.npy',arr)
        (out/'error21.json').write_text(json.dumps(dict(gate=gate21,columns=['before','after','energy','changed_groups'],per_question=arr.sum(1,dtype=np.float64).tolist())))
        (out/'coverage.json').write_text(json.dumps(dict(variant="last prompt W4A4 scale search",counts=counts,errors=errors.tolist())))
    return result
argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','docvqa','--docvqa',str(data_dir),'--rank','.2','--fast-decode','--verify','--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib','22000']
with patch.object(formal,"content_loss",lambda *args:None),patch.object(formal,"evaluate_model",traced),patch.object(sys,'argv',argv):budget.main()

metrics=json.loads((a.output/'summary.json').read_text())
metrics['execution']['answer_likelihood']='omitted for generation-only assessment'
(a.output/'summary.json').write_text(json.dumps(metrics,indent=2))
r=metrics['results']['docvqa_val']
samples=json.loads((a.output/'samples.json').read_text())['docvqa_val']
assert [x['doc']['questionId'] for x in samples]==json.loads((data_dir/'plan.json').read_text())['question_ids']
assert abs(sum(x['anls'] for x in samples)/n-r['anls,none'])<1e-8
assert not (a.output/'failures.jsonl').read_text().strip()
tokens={x['doc_id']:x['output_ids'] for x in map(json.loads,(a.output/'token_trace.jsonl').read_text().splitlines())}
assert set(tokens)==set(range(n))
result=dict(variant=a.output.name.split("-")[0],n=n,official=r,gate21=gate21)
if rerank:
    dec=json.loads((a.output/'decisions.json').read_text())
    assert all(tokens[x['doc_id']][0]==(x['ids'][1] if x['swap'] else x['post_penalty_top']) for x in dec)
    result['swaps']=sum(r['swap'] for r in dec)
(a.output/'diagnostic-summary.json').write_text(json.dumps(result,indent=2))
print(result)
