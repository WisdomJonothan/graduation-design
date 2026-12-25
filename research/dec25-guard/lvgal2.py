import argparse,json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path('/homeC/wujiaheng/masquant-repro');BASE=Path('/homeB/wujiaheng')
sys.path[:0]=[str(BASE/x) for x in ['masquant-equal-a4-20261203','masquant-train-group64-20261203','masquant-budget-20261202','masquant-stream-infer-20261201']]+[str(ROOT),str(ROOT/'author/masquant')]
import eval_budget as budget
import eval_train_contiguous64_128 as control
import textvqa_by_manifest as formal
ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--arm',required=True);ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--max-steps',type=int,default=-1,help='only guard generated steps 0..N (0=answer onset); -1 = all')
ap.add_argument('--max-swaps',type=int,default=0,help='cap swaps per question; 0 = unlimited')
ap.add_argument('--gap-max',type=float,default=1.0)
ap.add_argument('--topk',type=int,default=2,help='candidate set size at each decision (2..8)')
ap.add_argument('--no-vote',action='store_true',help='margin-only top1->top2 swap, ignore intermediate-layer vote (ablation control)')
a=ap.parse_args()
spec=json.loads((a.work/'registered.json').read_text());arm=spec['arms'][a.arm];plan=a.work/'plan.json';manifest=json.loads(plan.read_text());ids=manifest['original_doc_ids'];n=len(ids)
assert n in (286,500,1000,5000) and ids==sorted(set(ids))
for key in ['scales','cmc','mapping']:assert budget.sha256(Path(arm[key]))==arm[key+'_sha256']
original=formal.evaluate_model

def traced(model_path,model,out,limit):
    assert limit==n
    from quantize.int_linear import QuantLinear
    modules=[m for m in model.modules() if isinstance(m,QuantLinear)]
    assert len(modules)==252
    import torch
    llm=model.model.language_model
    layers=[23,27,31,33,34]
    hidden={}
    def attach(i):
        def capture(m,x,y):
            h=y if torch.is_tensor(y) else y[0]
            hidden[i]=h[0,-1].clone()
        llm.layers[i].register_forward_hook(capture)
    for i in layers:attach(i)
    def extract(logits):
        assert set(hidden)==set(layers)
        l=logits.reshape(-1,logits.shape[-1])[-1]
        ix=l.float().topk(8).indices
        if l.argmax()!=ix[0]:
            j=(ix==l.argmax()).nonzero().flatten()
            if len(j):ix[j[0]]=ix[0].clone()
            ix[0]=l.argmax()
        early=llm.norm(torch.stack([hidden[i] for i in layers]))
        hidden.clear()
        scores=early.float()@model.lm_head.weight.index_select(0,ix).float().T
        return ix,torch.cat([scores,l[ix].float()[None]],0)
    root=Path(__file__).resolve().parent
    coeff=json.loads((root/'rank17-fit.json').read_text())['pooled']
    decisions=[];all_decisions=[];state={'step':0}
    def adjust(module,args,output):
        if not active[0]:return
        lg=output.reshape(-1,output.shape[-1])[-1]
        ix,s=extract(lg)
        k=min(max(2,a.topk),len(ix))
        gap=s[:,0:1]-s[:,1:k]
        g=gap[-1]
        diff=g+((gap[:-1]-gap[-1]).clamp(-4,4)*s.new_tensor(coeff).reshape(-1,1)).sum(0)
        assert torch.isfinite(diff).all()
        step=state['step']
        in_scope=(a.max_steps<0 or step<=a.max_steps)
        used=(not a.no_vote)
        swapped_so_far=sum(r['swap'] for r in decisions)
        under_cap=(a.max_swaps<=0 or swapped_so_far<a.max_swaps)
        raw=bool(g.min()<=a.gap_max) and in_scope and under_cap
        elig=(g<=a.gap_max)
        if used: elig=elig&(diff<0)
        swap=raw and bool(elig.any())
        if swap:
            cand=torch.where(elig,diff,g.new_tensor(float('inf'))) if used else torch.where(elig,g,g.new_tensor(float('inf')))
            sel=int(cand.argmin().item())
        else:
            sel=0
        decisions.append(dict(doc_id=current[0],step=step,ids=ix[:k].tolist(),margin=float(g[sel]),adjusted=float(diff[sel]),alt=int(ix[1+sel]),scope=in_scope,swap=swap))
        state['step']=step+1
        pending[0]=True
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
                alt=r['alt']
                assert torch.isfinite(scores[0,alt])
                scores=scores.clone()
                scores[0,alt]=torch.nextafter(scores[0].max(),scores.new_tensor(float('inf')))
        return scores
    pending=[False];active=[False]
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
            row={'doc_id':i,'original_doc_id':ids[i],'question_id':manifest['question_ids'][i],'inputs':{k:control.tensor_record(kwargs[k]) for k in control.TENSOR_KEYS}}
            stream.write(json.dumps(row)+'\n');stream.flush();seen.add(i)
            pending[0]=False;active[0]=True;decisions.clear();state['step']=0
            from transformers import LogitsProcessorList
            kwargs['logits_processor']=LogitsProcessorList([*kwargs.get('logits_processor',[]),enforce])
            value=generate(**kwargs)
            assert not pending[0]
            all_decisions.extend(decisions)
            active[0]=False
            return value
        with patch.object(formal.adapter.LMMClass,'generate_until',request),patch.object(model,'generate',record):result=original(model_path,model,out,limit)
    assert seen==set(range(n))
    (out/'decisions.json').write_text(json.dumps(all_decisions))
    return result
argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib','12800']
with patch.object(formal,'evaluate_model',traced),patch.object(sys,'argv',argv):budget.main()
rows=[json.loads(x) for x in (a.output/'per_question_scores.jsonl').read_text().splitlines()]
assert [r['original_doc_id'] for r in rows]==ids and not (a.output/'failures.jsonl').read_text().strip()
p=a.output/'done.json';d=json.loads(p.read_text());d.update(verified=True,questions=n,official_score_percent=100*sum(r['score'] for r in rows)/n);p.write_text(json.dumps(d,indent=2)+'\n')
def readrows(p):return list(map(json.loads,p.read_text().splitlines()))
baseline=a.work/'out'
base=readrows(baseline/'per_question_scores.jsonl')
assert readrows(a.output/'input_tensor_trace.jsonl')==readrows(a.work/'out/input_tensor_trace.jsonl')
result=dict(method='W4A4 layer-vote decision guard',tag=f'max_steps={a.max_steps},max_swaps={a.max_swaps},gap_max={a.gap_max},vote={not a.no_vote}',n=n,base=100*sum(x['score'] for x in base)/n,new=d['official_score_percent'],better=sum(y['score']>x['score'] for x,y in zip(base,rows)),worse=sum(y['score']<x['score'] for x,y in zip(base,rows)))
acts=json.loads((a.output/'decisions.json').read_text())
sw=[r for r in acts if r['swap']]
result.update(decisions=len(acts),swaps=len(sw),swap_rate=len(sw)/max(1,len(acts)),swap_steps={})
from collections import Counter
result['swap_steps']=dict(Counter(r['step'] for r in sw).most_common(10))
result['swaps_by_question']=sum(1 for _ in set(r['doc_id'] for r in sw))
(out if False else a.output).joinpath('diagnostic-summary.json').write_text(json.dumps(result,indent=2))
print(result)
