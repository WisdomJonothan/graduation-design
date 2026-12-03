import argparse
import json
import pdb
import runpy
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import lmms_eval
import torch

from author_eval import ROOT, evaluator, TaskManager
from models import LMMClass as adapter
from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

TASK = "textvqa_val"


class NonFiniteHiddenStates(FloatingPointError):
    pass


def abort_sample():
    raise NonFiniteHiddenStates("Author decoder detected NaN hidden states")


def evaluate_model(model_path, model, output, limit):
    import os
    enabled=os.environ['DECODE_CACHE']=='1'
    from transformers import LogitsProcessor, LogitsProcessorList
    bias=float(os.environ['EOS_BIAS'])
    context={}
    generate=model.generate
    def trace_generate(*a,**kw):
        kw['use_cache']=enabled
        prompt_length=kw['input_ids'].shape[1]
        eos_id=kw['eos_token_id']
        assert eos_id==151645 and enabled and kw['max_new_tokens']==128
        class EosBias(LogitsProcessor):
            def __call__(self,input_ids,scores):
                if bias and input_ids.shape[1]>prompt_length:
                    scores=scores.clone()
                    scores[:,eos_id]+=bias
                return scores
        kw['logits_processor']=LogitsProcessorList([EosBias()])
        value=generate(*a,**kw)
        ids=value[0,kw['input_ids'].shape[-1]:].detach().cpu().tolist()
        cfg=model.generation_config.to_dict()
        eos=[eos_id]
        with (output/'token_trace.jsonl').open('a') as f:
            f.write(json.dumps({'doc_id':context['doc_id'],'use_cache':enabled,'eos_bias':bias,'effective_eos_id':eos_id,'input_ids':kw['input_ids'][0].cpu().tolist(),'output_ids':ids,'eos_positions':[i for i,t in enumerate(ids) if t in eos],'generation_config':cfg,'stop_criteria':str(kw.get('stopping_criteria'))},default=str)+'\n')
        return value
    model.generate=trace_generate
    original = adapter.LMMClass.generate_until
    progress = adapter.tqdm

    def quiet_progress(*args, **kwargs):
        kwargs["disable"] = True
        return progress(*args, **kwargs)

    def generate_until(self, requests):
        responses = []
        with (output / "predictions.jsonl").open("x", encoding="utf-8") as predictions:
            with (output / "failures.jsonl").open("x", encoding="utf-8") as failures:
                for number, request in enumerate(requests, 1):
                    _, _, _, doc_id, _, _ = request.args
                    context['doc_id']=int(doc_id)
                    failure = None
                    try:
                        response, = original(self, [request])
                    except (NonFiniteHiddenStates, torch.OutOfMemoryError) as error:
                        failure = {"doc_id": doc_id, "error": type(error).__name__, "detail": str(error)}
                        response = ""
                    if failure:
                        failures.write(json.dumps(failure) + "\n")
                        failures.flush()
                        if failure["error"] == "OutOfMemoryError":
                            torch.cuda.empty_cache()
                    predictions.write(json.dumps({"doc_id": doc_id, "prediction": response, "failure": failure},
                                                 ensure_ascii=False) + "\n")
                    predictions.flush()
                    from lmms_eval.tasks.textvqa.utils import textvqa_process_results
                    record={'answers':selected['answers'][doc_id].as_py(),
                            'question_id':selected['question_id'][doc_id].as_py()}
                    score=textvqa_process_results(record,[response])['exact_match']
                    with (output/'per_question_scores.jsonl').open('a') as scored:
                        scored.write(json.dumps({'doc_id':int(doc_id),
                            'original_doc_id':indices[doc_id],
                            'question_id':record['question_id'],'score':score})+'\n')
                    responses.append(response)
                    if number % 25 == 0:
                        print(f"TextVQA evaluated {number}/{len(requests)}", flush=True)
        return responses

    adapter.LMMClass.generate_until = generate_until
    adapter.tqdm = quiet_progress
    pdb.set_trace = abort_sample

    source = Path(lmms_eval.__file__).resolve().parent / "tasks" / "textvqa"
    files = sorted((ROOT / "data/textvqa-val").glob("validation-*-of-00003.parquet"))
    if len(files) != 3:
        raise RuntimeError("Expected all three TextVQA validation shards")
    wrapper = adapter.LMMClass(str(model_path), model)
    dtype = str(wrapper.model.dtype)
    attention = wrapper.model.config._attn_implementation
    if dtype != "torch.bfloat16" or attention != "flash_attention_2":
        raise RuntimeError(f"Unexpected TextVQA model configuration: {dtype}, {attention}")
    with TemporaryDirectory(dir=output) as directory:
        tasks = Path(directory)
        template = "_default_template_textvqa_yaml"
        yaml = (source / template).read_text()
        dataset_path = "dataset_path: lmms-lab/textvqa"
        assert dataset_path in yaml
        local = "dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    validation: "
        import pyarrow as pa
        import pyarrow.parquet as pq
        import random
        from bisect import bisect_left
        part=int(os.environ['DATA_PART'])
        assert part in (0,1) and limit==2500
        readers=[pq.ParquetFile(path) for path in files]
        assert sum(reader.metadata.num_rows for reader in readers)==5000
        indices=list(range(part*2500,(part+1)*2500))
        batches=[]
        offset=0
        for reader in readers:
            for group in range(reader.num_row_groups):
                end=offset+reader.metadata.row_group(group).num_rows
                take=indices[bisect_left(indices,offset):bisect_left(indices,end)]
                if take:
                    batch=reader.read_row_group(group)
                    batches.append(batch.take(pa.array([i-offset for i in take],type=pa.int64())))
                offset=end
        selected=pa.concat_tables(batches)
        assert selected.num_rows==2500
        question_ids=selected['question_id'].to_pylist()
        assert len(set(question_ids))==2500
        shard=tasks/'full_partition.parquet'
        pq.write_table(selected,shard)
        (output/'holdout_manifest.json').write_text(json.dumps({
            'source_shards':[str(path) for path in files],
            'original_doc_ids':indices,'question_ids':question_ids,
            'data_part':part,'scope':'Full5000 split into two disjoint2500 partitions'},indent=2))
        local += json.dumps([str(shard)])
        (tasks / template).write_text(yaml.replace(dataset_path, local, 1))
        for name in ("textvqa_val.yaml", "utils.py"):
            shutil.copyfile(source / name, tasks / name)
        result = evaluator.simple_evaluate(
            model=wrapper, tasks=[TASK], num_fewshot=0, batch_size=1, limit=limit,
            gen_kwargs="max_new_tokens=128", log_samples=True,
            task_manager=TaskManager(include_path=str(tasks), include_defaults=False),
            cli_args=SimpleNamespace(output_path=str(output), process_with_media=False),
        )
    samples = result.pop("samples")
    assert len(samples[TASK]) == (limit or 5000)
    result["execution"] = {"dtype": dtype, "attention": attention, "model": str(model_path),
                           "dataset_revision": "9c0699cd19768ac5ab97568f6b3cbac4c0062884"}
    for name, value in (("samples", samples), ("summary", result)):
        (output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    print(result["results"], flush=True)
    return result


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("bf16", "w4a4-all-noact-probe"), required=True)
    parser.add_argument("--limit", type=int)
    args, author_args = parser.parse_known_args()
    import os
    output = ROOT / "results" / ("full-a8-eos-"+os.environ['EOS_BIAS']+"-part"+os.environ['DATA_PART']+"-20261130")
    output.mkdir(exist_ok=False)
    if args.variant == "bf16":
        path = ROOT / "models/Qwen2.5-VL-3B-Instruct"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="flash_attention_2", local_files_only=True,
        ).eval()
        evaluate_model(path, model, output, args.limit)
    else:
        import sys
        import main

        def evaluate(llm, config, logger):
            from quantize.int_linear import QuantLinear
            modules=[(n,m) for n,m in llm.model.named_modules() if isinstance(m,QuantLinear)]
            assert os.environ['MODEL_GROUP']=='a8'
            assert len(modules)==252 and sum(m.Lv is not None for _,m in modules)==216
            assert all(m.act_quantizer.n_bits==8 and m.weight_quantizer.n_bits==4 for _,m in modules)
            original_generate=llm.model.generate
            def measured_generate(*a,**kw):
                value=original_generate(*a,**kw)
                count=value.shape[-1]-kw["input_ids"].shape[-1]
                with (output/"generation_lengths.jsonl").open("a") as f:
                    f.write(json.dumps({"generated_tokens":count,"generation_kwargs":{k:kw[k] for k in ("max_new_tokens","do_sample","temperature","top_p","num_beams") if k in kw}})+"\n")
                return value
            llm.model.generate=measured_generate
            (output/"probe_metadata.json").write_text(json.dumps({
                "activation_bits":8,"weight_bits":4,"CMC_count":216,
                "scope":"Matched original W4A8 calibration and CMC; EOS bias comparison on full5000 validation questions"
            },indent=2))
            return evaluate_model(config.model, llm.model, output, args.limit)

        main.evaluate = evaluate
        sys.argv[1:] = author_args
        runpy.run_path(str(ROOT / "author/masquant/infer_mas.py"), run_name="__main__")


if __name__ == "__main__":
    run()

