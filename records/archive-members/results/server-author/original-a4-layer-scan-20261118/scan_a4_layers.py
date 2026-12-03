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


def install_prefill_probe(model, output, context):
    import hashlib
    model.to("cuda").eval()
    captured = {}
    handles = []
    for layer, block in enumerate(model.model.language_model.layers):
        def observe(module, args, result, layer=layer):
            hidden = result[0] if isinstance(result, tuple) else result
            captured[str(layer)] = hidden.detach()[0, -1].cpu()
        handles.append(block.register_forward_hook(observe))
    def prefill(**kwargs):
        doc_id = context["doc_id"]
        inputs = {k:v for k,v in kwargs.items() if k in ("input_ids","attention_mask","pixel_values","image_grid_thw","pixel_values_videos","video_grid_thw","second_per_grid_ts")}
        assert bool(inputs["attention_mask"][0,-1])
        captured.clear()
        with torch.inference_mode():
            result=model(**inputs,use_cache=False)
            if output.name == 'original-a4-layer-scan':
                from quantize.int_linear import QuantLinear
                base_captured=dict(captured)
                ref=torch.load(ROOT/'results/answer-position/bf16-prefill'/f'reference-{doc_id}.pt',map_location='cpu',weights_only=True)
                assert torch.equal(inputs['input_ids'].cpu(),ref['input_ids'])
                logp=ref['logits'].log_softmax(-1)
                reference_token=int(ref['logits'].argmax())
                base_logits=result.logits[0,-1].float().cpu()
                def measure(logits):
                    logq=logits.log_softmax(-1)
                    return {'kl_to_bf16':float((logp.exp()*(logp-logq)).sum()),'bf16_token_prob':float(logq[reference_token].exp()),'first_token_match':int(logits.argmax())==reference_token}
                scan={'doc_id':doc_id,'scope':'one block A4 at a time, all other blocks activation quantization disabled; W4+originalA4scales+CMC fixed; development diagnostic, interactions not additive','base_noact':measure(base_logits),'layers':[]}
                for layer,block in enumerate(model.model.language_model.layers):
                    selected=[m for m in block.modules() if isinstance(m,QuantLinear)]
                    assert len(selected)==7
                    for m in selected:m.act_quantizer.change_n_bits(4)
                    try:
                        trial=model(**inputs,use_cache=False)
                        values=measure(trial.logits[0,-1].float().cpu())
                        scan['layers'].append({'layer':layer,**values,'kl_change_vs_noact':values['kl_to_bf16']-scan['base_noact']['kl_to_bf16']})
                        del trial
                    finally:
                        for m in selected:m.act_quantizer.change_n_bits(16)
                (output/f'scan-{doc_id}.json').write_text(json.dumps(scan,indent=2))
                captured.clear();captured.update(base_captured)
                print('SCAN_SAMPLE_COMPLETE',doc_id,flush=True)
        logits=result.logits[0,-1].float().cpu()
        ids=inputs["input_ids"].detach().cpu()
        raw={"input_ids":ids,"layers":dict(captured),"logits":logits}
        report={"doc_id":doc_id,"input_sha256":hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                "last_prompt_position":ids.shape[1]-1,
                "image_grid_thw":inputs["image_grid_thw"].tolist(),
                "pixel_values_sha256":hashlib.sha256(inputs["pixel_values"].detach().float().cpu().numpy().tobytes()).hexdigest(),
                "prefill_only":True,"layers":[]}
        top=torch.topk(logits,5)
        report["top5"]={"ids":top.indices.tolist(),"logits":top.values.tolist()}
        if output.name=="bf16-prefill":
            torch.save(raw,output/f"reference-{doc_id}.pt")
        else:
            reference=ROOT/"results/answer-position/bf16-prefill"/f"reference-{doc_id}.pt"
            ref=torch.load(reference,map_location="cpu",weights_only=True)
            ref_report=json.loads(reference.with_name(f"probe-{doc_id}.json").read_text())
            assert torch.equal(ids,ref["input_ids"])
            assert report["pixel_values_sha256"]==ref_report["pixel_values_sha256"]
            for layer,h in captured.items():
                a=h.float();b=ref["layers"][layer].float()
                report["layers"].append({"layer":int(layer),"norm":float(a.norm()),"bf16_norm":float(b.norm()),
                    "norm_ratio":float(a.norm()/b.norm().clamp_min(1e-12)),
                    "relative_rmse":float((a-b).norm()/b.norm().clamp_min(1e-12)),
                    "cosine":float(torch.nn.functional.cosine_similarity(a,b,dim=0))})
            logp=ref["logits"].log_softmax(-1); logq=logits.log_softmax(-1)
            token=int(ref["logits"].argmax())
            report.update(bf16_first_token=token,first_token_match=int(logits.argmax())==token,
                bf16_token_probability=float(logq[token].exp()),
                bf16_token_rank=1+int((logits>logits[token]).sum()),
                kl_bf16_quant=float((logp.exp()*(logp-logq)).sum()))
        (output/f"probe-{doc_id}.json").write_text(json.dumps(report,indent=2))
        token=logits.argmax().reshape(1,1).to(inputs["input_ids"].device)
        return torch.cat([inputs["input_ids"],token],dim=1)
    model.generate=prefill


def evaluate_model(model_path, model, output, limit):
    if output.name in ('original-a4-noact-prefill','original-a4-layer-scan'):
        from quantize.int_linear import QuantLinear
        modules=[m for m in model.modules() if isinstance(m,QuantLinear)]
        assert len(modules)==252
        for m in modules: m.act_quantizer.change_n_bits(16)
    context = {}
    install_prefill_probe(model, output, context)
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
                    context["doc_id"] = int(doc_id)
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
        local += json.dumps([str(file) for file in files])
        (tasks / template).write_text(yaml.replace(dataset_path, local, 1))
        for name in ("textvqa_val.yaml", "utils.py"):
            shutil.copyfile(source / name, tasks / name)
        result = evaluator.simple_evaluate(
            model=wrapper, tasks=[TASK], num_fewshot=0, batch_size=1, limit=limit,
            gen_kwargs="max_new_tokens=1", log_samples=True,
            task_manager=TaskManager(include_path=str(tasks), include_defaults=False),
            cli_args=SimpleNamespace(output_path=str(output), process_with_media=False),
        )
    result["diagnostic_scope"] = "Prefill-only diagnostic; one-token exact-match scores are not task accuracy."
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
    parser.add_argument("--variant", choices=("bf16-prefill", "a8cal-prefill", "original-a4-prefill", "original-a4-noact-prefill", "original-a4-layer-scan"), required=True)
    parser.add_argument("--limit", type=int)
    args, author_args = parser.parse_known_args()
    output = ROOT / "results/answer-position" / args.variant
    output.mkdir(parents=True, exist_ok=False)
    if args.variant == "bf16-prefill":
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
            return evaluate_model(config.model, llm.model, output, args.limit)

        main.evaluate = evaluate
        sys.argv[1:] = author_args
        runpy.run_path(str(ROOT / "author/masquant/infer_mas.py"), run_name="__main__")


if __name__ == "__main__":
    run()

