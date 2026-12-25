"""AOP: onset-token activation precision. Modes:
  --pos onset : only the prefill last-prompt-token (answer onset) gets --bits activation precision
  --pos mid   : only the middle prompt token gets it (control position)
  --pos all   : all prompt tokens get it (activation-precision ceiling ablation)
All other tokens stay W4A4 and the weights stay 4-bit. Training-free, no new params."""
import argparse,json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path('/homeC/wujiaheng/masquant-repro');BASE=Path('/homeB/wujiaheng')
sys.path[:0]=[str(BASE/x) for x in ['masquant-equal-a4-20261203','masquant-train-group64-20261203','masquant-budget-20261202','masquant-stream-infer-20261201']]+[str(ROOT),str(ROOT/'author/masquant')]
import eval_budget as budget
import eval_train_contiguous64_128 as control
import textvqa_by_manifest as formal
ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--arm',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--bits',type=int,default=16);ap.add_argument('--pos',type=str,default='onset');a=ap.parse_args()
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
    mode=a.bits; pos=a.pos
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
                if pos=='all': sl=slice(None)
                elif pos=='onset': sl=slice(-1,None)
                else: sl=slice(x.shape[1]//2,(x.shape[1]//2)+1)
                zz=x[0,sl]
                sh=zz.shape
                z=zz.index_select(1,perm).contiguous().reshape(-1,64)
                if mode==16:
                    zq=z
                else:
                    s8=z.abs().amax(-1,keepdim=True).clamp_min(1e-8)/127.0
                    zq=(z/s8).round().clamp(-127,127)*s8
                outt=zq.reshape(sh).index_select(1,inv)
                y[0,sl].copy_(outt)
                counts[j]+=1
            return y
        m.register_forward_pre_hook(reset)
        m.act_quantizer.register_forward_hook(replace)
    for j,m in enumerate(modules):attach(j,m)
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
            value=generate(**kwargs)
            return value
        with patch.object(formal.adapter.LMMClass,'generate_until',request),patch.object(model,'generate',record):result=original(model_path,model,out,limit)
    assert seen==set(range(n))
    assert counts==[n]*252,counts
    (out/'aop.json').write_text(json.dumps(dict(mode=mode,pos=pos,layers=252,counts=counts)))
    return result
argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib',str(arm['parts'][a.work.name.replace('input-','textvqa-')]['cap_mib'])]
with patch.object(formal,'evaluate_model',traced),patch.object(sys,'argv',argv):budget.main()
rows=[json.loads(x) for x in (a.output/'per_question_scores.jsonl').read_text().splitlines()]
assert [r['original_doc_id'] for r in rows]==ids and not (a.output/'failures.jsonl').read_text().strip()
p=a.output/'done.json';d=json.loads(p.read_text());d.update(verified=True,questions=n,official_score_percent=100*sum(r['score'] for r in rows)/n);p.write_text(json.dumps(d,indent=2)+'\n')
def readrows(p):return list(map(json.loads,p.read_text().splitlines()))
baseline=a.work/'out'
base=readrows(baseline/'per_question_scores.jsonl')
assert readrows(a.output/'input_tensor_trace.jsonl')==readrows(a.work/'out/input_tensor_trace.jsonl')
assert [x['question_id'] for x in base]==[x['question_id'] for x in rows]
result=dict(method=f'W4A4 with {a.bits}-bit {a.pos}-token activation',n=n,base=100*sum(x['score'] for x in base)/n,new=d['official_score_percent'],better=sum(y['score']>x['score'] for x,y in zip(base,rows)),worse=sum(y['score']<x['score'] for x,y in zip(base,rows)))
(a.output/'diagnostic-summary.json').write_text(json.dumps(result,indent=2))
print(result)
