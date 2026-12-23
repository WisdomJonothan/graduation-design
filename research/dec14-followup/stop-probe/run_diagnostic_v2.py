import argparse,json,sys
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import AutoTokenizer
ROOT=Path('/homeC/wujiaheng/masquant-repro');BASE=Path('/homeB/wujiaheng')
sys.path[:0]=[str(BASE/x) for x in ['masquant-equal-a4-20261203','masquant-train-group64-20261203','masquant-budget-20261202','masquant-stream-infer-20261201']]+[str(ROOT),str(ROOT/'author/masquant')]
import eval_budget as budget
import eval_train_contiguous64_128 as control
import textvqa_by_manifest as formal
ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--arm',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
spec=json.loads((a.work/'registered.json').read_text());arm=spec['arms'][a.arm];plan=a.work/'plan.json';manifest=json.loads(plan.read_text());ids=manifest['original_doc_ids'];n=len(ids)
assert n==24 and ids==sorted(set(ids))
for key in ['scales','cmc','mapping']:assert budget.sha256(Path(arm[key]))==arm[key+'_sha256']
original=formal.evaluate_model
def traced(model_path,model,out,limit):
    assert limit==n
    until=formal.adapter.LMMClass.generate_until;generate=model.generate;current=[None];seen=set()
    def request(adapter,requests):
        assert len(requests)==1 and current[0] is None
        current[0]=int(requests[0].args[3])
        try:return until(adapter,requests)
        finally:current[0]=None
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    with (out/'input_tensor_trace.jsonl').open('x') as stream, (out/'stop-diagnostic.jsonl').open('x') as diagnostics:
        @torch.inference_mode()
        def measure(kwargs, item):
            prompt=kwargs['input_ids']
            suffix=tokenizer(item['reference'],add_special_tokens=False,return_tensors='pt').input_ids.to(prompt.device)
            assert suffix.ndim==2 and suffix.shape[1]>=1
            eos = kwargs.get('eos_token_id', model.generation_config.eos_token_id)
            eos = [eos] if isinstance(eos, int) else list(eos)
            assert eos and all(not bool((suffix == token).any()) for token in eos)
            model_inputs = {k: kwargs[k] for k in ('pixel_values', 'image_grid_thw')}
            model_inputs['input_ids'] = torch.cat((prompt, suffix), dim=-1)
            mask = kwargs['attention_mask']
            model_inputs['attention_mask'] = torch.cat((mask, mask.new_ones(suffix.shape)), dim=-1)
            window = suffix.shape[1] + 1
            def keep_boundaries(_module, args):
                return (args[0][:, -window:, :],)
            handle = model.lm_head.register_forward_pre_hook(keep_boundaries)
            try:
                logits = model(**model_inputs, use_cache=False).logits.float()[0]
            finally:
                handle.remove()
            assert logits.shape[0] == window and bool(torch.isfinite(logits).all())
            probs = logits.softmax(dim=-1)
            stop = probs[:, eos].sum(dim=-1)
            next_logits = logits[-1].clone()
            next_logits[eos] = float('-inf')
            target_probs = probs[:-1].gather(1, suffix[0, :, None])[:, 0]
            report = {
                'question_id': item['question_id'],
                'answer_ids': suffix[0].tolist(),
                'stop_ids': eos,
                'reference_token_probs': target_probs.tolist(),
                'premature_stop_probs': stop[:-1].tolist(),
                'first_reference_token_is_top1': int(logits[0].argmax()) == int(suffix[0, 0]),
                'eos_prob_after_answer': float(stop[-1]),
                'eos_margin_after_answer': float(logits[-1, eos].max() - next_logits.max()),
                'best_continuation_token_id': int(next_logits.argmax()),
            }
            diagnostics.write(json.dumps(report)+'\n')
            diagnostics.flush()
        def record(*args,**kwargs):
            i=current[0];assert i is not None and i not in seen and not args
            row={'doc_id':i,'original_doc_id':ids[i],'question_id':manifest['question_ids'][i],'inputs':{k:control.tensor_record(kwargs[k]) for k in control.TENSOR_KEYS}}
            stream.write(json.dumps(row)+'\n');stream.flush();seen.add(i)
            measure(kwargs,manifest["items"][i])
            return generate(**kwargs)
        with patch.object(formal.adapter.LMMClass,'generate_until',request),patch.object(model,'generate',record):result=original(model_path,model,out,limit)
    assert seen==set(range(n));return result
argv=['eval_budget.py','--root',str(ROOT),'--work',arm['runtime_work'],'--method','group64-modal','--fit-dir','fit','--dataset','textvqa','--rank','.2','--fast-decode','--verify','--plan',str(plan),'--scales',arm['scales'],'--cmc',arm['cmc'],'--mapping',arm['mapping'],'--output',str(a.output),'--gpu-cap-mib','12800']
with patch.object(formal,'evaluate_model',traced),patch.object(sys,'argv',argv):budget.main()
rows=[json.loads(x) for x in (a.output/'per_question_scores.jsonl').read_text().splitlines()]
assert [r['original_doc_id'] for r in rows]==ids and not (a.output/'failures.jsonl').read_text().strip()
p=a.output/'done.json';d=json.loads(p.read_text());d.update(verified=True,questions=n,official_score_percent=100*sum(r['score'] for r in rows)/n);p.write_text(json.dumps(d,indent=2)+'\n')
