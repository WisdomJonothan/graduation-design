"""Freeze and evaluate a proportional, stratified ScienceQA sample under author MAS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys

project = Path.home() / "masquant-repro"
base = Path(__file__).resolve().parent
strict = base.parent / "masquant-full-w4a4-20261201"
sys.path[:0] = [str(project), str(project/"author/masquant")]
import scienceqa_full_eval as entry


def freeze():
    import pyarrow.parquet as pq
    flags = pq.read_table(entry.DATA, columns=["image"])["image"].is_valid().to_pylist()
    strata = [[i for i, flag in enumerate(flags) if flag == k] for k in (True, False)]
    assert [len(ids) for ids in strata] == [2017, 2224]
    rng = random.Random(20261203)
    n_image = round(128 * len(strata[0]) / len(flags))
    groups = [sorted(rng.sample(pool, n)) for pool, n in zip(strata, [n_image,128-n_image])]
    result = {"seed": 20261203, "sampling": "Python Random simple random sample without replacement within image and text strata",
              "full_counts": [2017,2224], "sample_counts": [n_image,128-n_image], "image_ids": groups[0],
              "text_ids": groups[1], "original_doc_ids": sorted(groups[0]+groups[1]), "dataset_sha256": entry.sha(entry.DATA)}
    plan = base / "native128-plan.json"
    data = (json.dumps(result, indent=2)+"\n").encode()
    if plan.exists():
        assert plan.read_bytes() == data
    else:
        with plan.open("xb") as dst:
            dst.write(data)
    print(result["sample_counts"],hashlib.sha256(data).hexdigest())


def evaluate():
    import torch
    import pyarrow as pa
    import main
    from quantize.int_linear import QuantLinear
    selected = json.loads((base/"native128-plan.json").read_text())
    load_full = entry.load
    indices = selected["original_doc_ids"]
    def load_subset(kind):
        assert kind == "all"
        table, ids = load_full(kind)
        assert ids == list(range(4241))
        return table.take(pa.array(indices)), indices
    entry.load = load_subset
    output = base / "native128"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    params, = (project/"results/w4a4-work/training").rglob("mas_parameters.pth")
    model_path = project / "models/Qwen2.5-VL-3B-Instruct"
    def evaluate_native(llm, config, logger):
        model = llm.model.to("cuda").eval()
        mods = [m for m in model.modules() if isinstance(m,QuantLinear)]
        assert len(mods) == 252 and sum(m.Lv is not None for m in mods) == 216
        assert all(m.act_quantizer.n_bits == m.weight_quantizer.n_bits == 4 for m in mods)
        # Observe native modality dispatch for each prefill without altering any inputs.
        calls = {}
        def observe(_m, args):
            if args[0].shape[1] != 1:
                key = "text_only" if all(v is None for v in args[1]) else "with_image"
                calls[key] = calls.get(key,0) + 1
        layer = next(m for n,m in model.named_modules() if n.endswith("layers.0.self_attn.q_proj"))
        layer.register_forward_pre_hook(observe)
        entry.evaluate_model(str(model_path),model,output,subset="all")
        assert calls == {"text_only":len(selected["text_ids"]), "with_image":len(selected["image_ids"])}
        (output/"dispatch.json").write_text(json.dumps(calls,indent=2))
    main.evaluate = evaluate_native
    os.environ.update(inference_mode="split_scales",SCIENCEQA_RUN_ID="native-A4-stratified128-20261202",
                      DECODE_CACHE="1",EOS_BIAS="0")
    os.chdir(project/"author/masquant")
    sys.argv = ["infer_mas.py","--model",str(model_path),"--net","qwen2.5-vl-3b","--mode","infer","--wbits","4",
                "--abits","4","--quantize","--LR","--rank","0.2","--quant_cmc","0","--seed","2",
                "--scales_path",str(params),"--save_low_rank_adapters",str(project/"results/w4a4-work/cmc-rank02.pt"),
                "--output_dir",str(base/"native128-loader")]
    runpy.run_path(str(project/"author/masquant/infer_mas.py"),run_name="__main__")


def paired():
    import numpy as np
    sample = json.loads((base/"native128-plan.json").read_text())
    paths = {"native":base/"native128", "strict":strict/"strict-science4241-maskfixed", "bf16":base/"bf16-full"}
    vectors = {}
    protocol = []
    for method,path in paths.items():
        records = json.loads((path/"records.json").read_text())
        table = {r["original_doc_id"]:r for r in records}
        assert len(records) == len(table) == (128 if method=="native" else 4241)
        vectors[method] = {i:table[i]["score"] for i in sample["original_doc_ids"]}
        m=json.loads((path/"manifest.json").read_text())
        protocol.append([m[k] for k in ["sha256","max_new_tokens","scorer_sha256","adapter_sha256","evaluation_sha256","attention","eos_bias"]])
    assert all(p==protocol[0] for p in protocol) and (paths["native"]/"dispatch.json").exists()
    rng=np.random.default_rng(sample["seed"])
    weighted_draws=np.zeros(20000)
    result={"seed":sample["seed"],"paired_question_bootstrap":"20000 resamples within each stratum; full stratum proportions for weighted total"}
    for k,pop in [("image_ids",2017),("text_ids",2224),("original_doc_ids",4241)]:
        ids=sample[k]
        a,b=[np.array([vectors[m][i] for i in ids]) for m in ["native","strict"]]
        delta=b-a
        result[k]={"n":len(ids), "scores":{m:100*np.mean([z[i] for i in ids]) for m,z in vectors.items()},
                  "wins":int((delta>0).sum()),"losses":int((delta<0).sum()),"delta_pp":100*delta.mean()}
        if k != "original_doc_ids":
            draws=100*delta[rng.integers(0,len(ids),(20000,len(ids)))].mean(axis=1)
            weighted_draws+=pop/4241*draws
            result[k]["ci95_pp"]=np.quantile(draws,[.025,.975]).tolist()
    result["population_weighted_gain_pp"]=sum(result[k]["delta_pp"]*n/4241 for k,n in [("image_ids",2017),("text_ids",2224)])
    result["weighted_ci95_pp"]=np.quantile(weighted_draws,[.025,.975]).tolist()
    (base/"native128-paired.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["freeze","evaluate","paired"])
    args=p.parse_args()
    {"freeze":freeze,"evaluate":evaluate,"paired":paired}[args.phase]()
