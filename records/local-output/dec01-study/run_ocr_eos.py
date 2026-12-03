import json
import pdb
import os
from pathlib import Path
import runpy

import torch

from ocr_eos_shard_eval import ROOT, evaluate_model
from models import LMMClass as adapter_module


class NonFiniteHiddenStates(FloatingPointError):
    pass


def abort_sample():
    raise NonFiniteHiddenStates("Author decoder detected NaN hidden states")


pdb.set_trace = abort_sample
original = adapter_module.LMMClass.generate_until
context={}
progress = adapter_module.tqdm


def quiet_progress(*args, **kwargs):
    kwargs["disable"] = True
    return progress(*args, **kwargs)


adapter_module.tqdm = quiet_progress


def generate_until(self, requests):
    responses = []
    for number, request in enumerate(requests, 1):
        question, _, _, doc_id, task, split = request.args
        context["doc_id"]=int(doc_id)
        issue = None
        try:
            response, = original(self, [request])
        except (NonFiniteHiddenStates, torch.OutOfMemoryError) as error:
            issue = {"doc_id": doc_id, "task": task, "split": split,
                     "question": question, "error": type(error).__name__,
                     "detail": str(error)}
            response = ""
        if issue is not None:
            with failure_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(issue, ensure_ascii=False) + "\n")
            if issue["error"] == "OutOfMemoryError":
                torch.cuda.empty_cache()
            print(f"Failed OCRBench doc {doc_id}: {issue['error']}", flush=True)
        with prediction_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"doc_id": doc_id, "prediction": response, "failure": issue},
                                    ensure_ascii=False) + "\n")
        responses.append(response)
        if number % 25 == 0:
            print(f"OCRBench evaluated {number}/{len(requests)} requests", flush=True)
    return responses


label = os.environ["EXPERIMENT_LABEL"]
output = ROOT / "results" / f"author-{label}-full"
output.mkdir(parents=True, exist_ok=True)
failure_log = output / "failures.jsonl"
prediction_log = output / "predictions.jsonl"
for log in (failure_log, prediction_log):
    log.touch(exist_ok=False)
adapter_module.LMMClass.generate_until = generate_until
import main

def evaluate(llm, args, logger):
    from quantize.int_linear import QuantLinear
    from transformers import LogitsProcessor, LogitsProcessorList
    modules=[m for m in llm.model.modules() if isinstance(m,QuantLinear)]
    assert len(modules)==252
    assert all(m.act_quantizer.n_bits==6 and m.weight_quantizer.n_bits==4 for m in modules)
    assert sum(m.Lv is not None for m in modules)==216
    bias=float(os.environ['EOS_BIAS'])
    assert bias in (0,2)
    original_generate=llm.model.generate
    def measured_generate(*a,**kw):
        eos_id=kw['eos_token_id']
        assert eos_id==151645 and kw['max_new_tokens']==128
        kw['use_cache']=True
        prompt_length=kw['input_ids'].shape[1]
        class EosBias(LogitsProcessor):
            def __call__(self,input_ids,scores):
                if bias and input_ids.shape[1]>prompt_length:
                    scores=scores.clone()
                    scores[:,eos_id]+=bias
                return scores
        kw['logits_processor']=LogitsProcessorList([EosBias()])
        value=original_generate(*a,**kw)
        generated=value[0,prompt_length:].detach().cpu().tolist()
        with (output/'token_trace.jsonl').open('a') as f:
            f.write(json.dumps({'doc_id':context['doc_id'],
                'original_doc_id':int(os.environ['DATA_PART'])*500+context['doc_id'],
                'input_ids':kw['input_ids'][0].cpu().tolist(),'output_ids':generated,
                'eos_bias':bias,'eos_id':eos_id,'use_cache':True})+'\n')
        return value
    llm.model.generate=measured_generate
    (output/'quantization_metadata.json').write_text(json.dumps({
        'model':str(args.model),'weight_bits':4,'activation_bits':6,
        'CMC_count':216,'eos_bias':bias,'start_after_first_token':True,
        'max_new_tokens':128,'actual_decoder_attention':'sdpa'},indent=2))
    return evaluate_model(args.model, llm.model, limit=500, label=label)

main.evaluate = evaluate
if label == "smoothquant-w4a8":
    main.main_entry()
else:
    runpy.run_path(str(ROOT / "author/masquant/infer_mas.py"), run_name="__main__")
