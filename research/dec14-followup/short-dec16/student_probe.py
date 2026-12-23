from short_inputs import short_inputs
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

import torch
from statistics import mean

class ProbeComplete(Exception):
    pass

@torch.inference_mode()
def diagnose(model_path,model,out,limit):
    teacher=Path(__file__).resolve().parent
    draw=a.work.name.split('-')[0]
    cache=json.loads((teacher.parent/'experiment-2-inputs.json').read_text())['sources'][draw]['path']
    data=torch.load(cache,map_location='cpu',weights_only=False)
    results=[]
    for i in range(128):
        ref=torch.load(teacher/f'{draw}-{i:03d}.pt',map_location='cpu',weights_only=True)
        batch={k:v.cuda() for k,v in short_inputs(data[i],i).items()}
        assert torch.equal(batch['input_ids'].cpu(),ref['prompt'])
        answer=ref['answer'].cuda()
        size=answer.numel()
        batch['input_ids']=torch.cat([batch['input_ids'],answer[None,:-1]],1)
        mask=batch['attention_mask']
        batch['attention_mask']=torch.cat([mask,mask.new_ones((1,size-1))],1)
        hook=model.lm_head.register_forward_pre_hook(lambda module,args:(args[0][:,-size:,:],))
        try:
            logits=model(**batch,use_cache=False).logits[0].float()
        finally:
            hook.remove()
        assert logits.size(0)==size and torch.isfinite(logits).all()
        logprobs=logits.log_softmax(-1)
        matches=(logits.argmax(-1)==answer).float()
        p=ref['top_probs'].cuda()
        selected=logprobs.gather(1,ref['top_ids'].cuda().long())
        tail=ref['remaining_mass'].cuda()
        qtail=(1-selected.exp().sum(-1)).clamp_min(1e-12)
        kl=(p*(p.clamp_min(1e-12).log()-selected)).sum(-1)+tail*(tail.clamp_min(1e-12).log()-qtail.log())
        row=dict(index=i,first_match=float(matches[0]),avg_match=float(matches.mean()),kl=float(kl.mean()),
                 first_kl=float(kl[0]),tokens=size)
        ended=int(answer[-1]) in (151645,151643)
        row.update(ended=ended, prompt_type=i%4, end_match=float(matches[-1]) if ended else None,
                   body_match=float(matches[1:-1].mean()) if ended and size>2 else None,
                   content_match=float(matches[:-1].mean()) if ended and size>1 else None)
        results.append(row)
        with (out/'diagnostic.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+chr(10))
    report={k:mean(r[k] for r in results) for k in ('first_match','avg_match','kl','first_kl')}
    (out/'diagnostic-summary.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    raise ProbeComplete

argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib','12800']
try:
    with patch.object(formal,'evaluate_model',diagnose),patch.object(sys,'argv',argv):
        budget.main()
except ProbeComplete:
    pass
