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
import stream_mas
calibration = a.work.parent
indices = torch.load(calibration/'dec15-channel-clip-indices.pt',map_location='cpu',weights_only=True)
indices = {name: value for name, value in indices.items() if name.endswith('self_attn.q_proj')}
grid = json.loads((calibration/'dec15-channel-clip.json').read_text())['grid']
native_quantize = stream_mas.mas_quantize_model
native_convert = stream_mas.convert_projection
changed = {}

@torch.no_grad()
def apply_calibration(model,low_rank_adapters,text_scales,vision_scales,audio_scales,args):
    names = {id(scale):name for name,scale in text_scales.items()}
    def convert(module, scales, factors):
        name = names[id(scales[0])]
        if name not in indices:
            return native_convert(module,scales,factors)
        scaled = (module.weight * scales[0]).bfloat16()
        ratios = torch.tensor(grid,device=scaled.device)[indices[name].long().to(scaled.device),None]
        bound = (scaled.abs().amax(1,keepdim=True).float()*ratios).bfloat16()
        native_convert(module,scales,factors)
        updated = module.weight_quantizer(scaled.clamp(-bound,bound))
        assert torch.isfinite(updated).all() and updated.shape==module.q_weight.shape
        changed[name] = int((updated != module.q_weight).sum())
        assert changed[name]>0
        module.q_weight.copy_(updated)
    with patch.object(stream_mas,'convert_projection',convert):
        result = native_quantize(model,low_rank_adapters,text_scales,vision_scales,audio_scales,args)
    assert changed.keys()==indices.keys() and len(changed)==3
    (a.output/'changes.json').write_text(json.dumps(changed,indent=2))
    return result
stream_mas.mas_quantize_model = apply_calibration

original=formal.evaluate_model
def traced(model_path,model,out,limit):
    assert limit==n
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
            return generate(**kwargs)
        with patch.object(formal.adapter.LMMClass,'generate_until',request),patch.object(model,'generate',record):result=original(model_path,model,out,limit)
    assert seen==set(range(n));return result
argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib','12800']
with patch.object(formal,'evaluate_model',traced),patch.object(sys,'argv',argv):budget.main()
rows=[json.loads(x) for x in (a.output/'per_question_scores.jsonl').read_text().splitlines()]
assert [r['original_doc_id'] for r in rows]==ids and not (a.output/'failures.jsonl').read_text().strip()
p=a.output/'done.json';d=json.loads(p.read_text());d.update(verified=True,questions=n,official_score_percent=100*sum(r['score'] for r in rows)/n);p.write_text(json.dumps(d,indent=2)+'\n')

prior=a.work.parent/'experiment-2-draw1-seed3-full/mean/out'
def read_rows(folder,filename):
    return list(map(json.loads,(folder/filename).read_text().splitlines()))
prior_inputs={r['question_id']:r['inputs'] for r in read_rows(prior,'input_tensor_trace.jsonl')}
for r in read_rows(a.output,'input_tensor_trace.jsonl'):
    assert r['inputs']==prior_inputs[r['question_id']]
prior_scores={r['question_id']:r for r in read_rows(prior,'per_question_scores.jsonl')}
before=[prior_scores[r['question_id']] for r in rows]
assert [r['question_id'] for r in before]==[r['question_id'] for r in rows]
comparison=dict(questions=n,baseline=100*sum(r['score'] for r in before)/n,
                candidate=d['official_score_percent'],changed_projections=changed)
(a.output/'paired.json').write_text(json.dumps(comparison,indent=2))
