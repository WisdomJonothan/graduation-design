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
    draw={'draw1':'draw2','draw2':'draw1'}[a.work.name.split('-')[0]]
    cache=json.loads((teacher.parent/'experiment-2-inputs.json').read_text())['sources'][draw]['path']
    data=torch.load(cache,map_location='cpu',weights_only=False)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen2.5-VL-3B-Instruct',local_files_only=True)
    def normalize(ids):
        return ' '.join(tok.decode(ids,skip_special_tokens=True).casefold().split())
    results=[]
    for i in range(128):
        ref=torch.load(teacher/f'{draw}-{i:03d}.pt',map_location='cpu',weights_only=True)
        batch={k:v.cuda() for k,v in short_inputs(data[i],i).items()}
        assert torch.equal(batch['input_ids'].cpu(),ref['prompt'])
        answer=ref['answer'].tolist()
        seq=model.generate(**batch,do_sample=False,num_beams=1,max_new_tokens=32,
            use_cache=True,repetition_penalty=1.0,temperature=None,top_p=None,top_k=None)
        ids=seq[0,batch['input_ids'].shape[1]:].tolist()
        gold=normalize(answer)
        guess=normalize(ids)
        ended=ids[-1] in (151645,151643)
        row=dict(test_draw=draw,index=i,prompt_type=i%4,ids=ids,ref_ids=answer,first_match=ids[0]==answer[0],
            exact=ids==answer,normalized=bool(gold) and guess==gold,ended=ended,tokens=len(ids),
            drift=ids[0]==answer[0] and guess!=gold,ref_none=gold=='none',pred_none=guess=='none')
        results.append(row)
        with (out/'diagnostic.jsonl').open('a') as stream:
            print(json.dumps(row),file=stream)
    report={k:mean(r[k] for r in results) for k in ('first_match','exact','normalized','ended','tokens','drift')}
    (out/'diagnostic-summary.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
    raise ProbeComplete

argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib','12800']
try:
    with patch.object(formal,'evaluate_model',diagnose),patch.object(sys,'argv',argv):
        budget.main()
except ProbeComplete:
    pass
