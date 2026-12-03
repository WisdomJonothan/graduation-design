import json
import random
import statistics
from pathlib import Path

results = Path("results")
expected = sorted(random.Random(20261130).sample(range(1200,5000),128))[32:]
all_runs = {}
summaries = {}
paired_rows = []

def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

for model in ("a6",):
    for bias in (0,2):
        folder = results / f"eos-length128-{model}-{bias}-20261130"
        manifest = json.loads((folder / "holdout_manifest.json").read_text())
        assert manifest["original_doc_ids"] == expected
        samples = json.loads((folder/"samples.json").read_text())["textvqa_val"]
        tokens = read_lines(folder/"token_trace.jsonl")
        predictions = read_lines(folder/"predictions.jsonl")
        assert len(samples)==len(tokens)==len(predictions)==96
        assert len(set(manifest["question_ids"]))==96
        assert all(row["failure"] is None for row in predictions)
        assert not (folder/"failures.jsonl").read_text().strip()
        for i,(s,t,p) in enumerate(zip(samples,tokens,predictions)):
            assert s["doc_id"]==p["doc_id"]==i
            assert s["doc"]["question_id"]==manifest["question_ids"][i]
            assert t["use_cache"] and t["eos_bias"]==bias and t["effective_eos_id"]==151645
        official = json.loads((folder/"summary.json").read_text())["results"]["textvqa_val"]["exact_match,none"]
        assert abs(official-statistics.mean(s["exact_match"] for s in samples))<1e-9
        all_runs[model,bias] = (manifest,samples,tokens,predictions)
        summaries[f"{model}_bias{bias}"] = {
            "score":official*100,
            "positive_scores":sum(s["exact_match"]>0 for s in samples),
            "eos":sum(t["output_ids"][-1]==151645 for t in tokens),
            "at_cap":sum(len(t["output_ids"])==128 for t in tokens),
            "median_length":statistics.median(len(t["output_ids"]) for t in tokens),
        }
for model in ("a6",):
    first,second = all_runs[model,0],all_runs[model,2]
    assert first[0]==second[0]
    delta = []
    for i,(s0,s2,t0,t2,p0,p2) in enumerate(zip(first[1],second[1],first[2],second[2],first[3],second[3])):
        assert s0["doc"]==s2["doc"] and t0["input_ids"]==t2["input_ids"]
        a,b = t0["output_ids"],t2["output_ids"]
        assert a[0]==b[0]
        assert b[:-1]==a[:len(b)-1] and (b[-1]==151645 or a==b)
        difference = s2["exact_match"]-s0["exact_match"]
        delta.append(difference)
        paired_rows.append({
            "model":model,"original_doc_id":expected[i],"question_id":s0["doc"]["question_id"],
            "question":s0["doc"]["question"],"answers":s0["doc"]["answers"],
            "original":p0["prediction"],"biased":p2["prediction"],
            "score_original":s0["exact_match"],"score_biased":s2["exact_match"],
            "length_original":len(a),"length_biased":len(b),
        })
    rng = random.Random(2)
    boot = sorted(statistics.mean(rng.choices(delta,k=96))*100 for _ in range(10000))
    summaries[f"{model}_paired"] = {
        "gain":statistics.mean(delta)*100,"improved":sum(v>0 for v in delta),
        "worsened":sum(v<0 for v in delta),"within_batch_bootstrap95":[boot[250],boot[9749]],
    }
assert all(run[0]==all_runs["a6",0][0] for run in all_runs.values())
for run in all_runs.values():
    assert all(a["doc"]==b["doc"] for a,b in zip(run[1],all_runs["a6",0][1]))
    assert all(a["input_ids"]==b["input_ids"] for a,b in zip(run[2],all_runs["a6",0][2]))
old_ids=json.loads((results/"matched-bits-6-20261130/holdout_manifest.json").read_text())["question_ids"]
assert not set(old_ids)&set(all_runs["a6",0][0]["question_ids"])
historical = json.loads((results/"eos-validation96-audit-20261130.json").read_text())["summary"]
prefix_checks = {}
for bias in (0,2):
    old_folder = results/f"eos-validation96-a6-{bias}-20261130"
    previous = read_lines(old_folder/"token_trace.jsonl")
    current = all_runs["a6",bias][2]
    assert len(previous)==len(current)==96
    count = 0
    continued = 0
    for old,new in zip(previous,current):
        assert old["input_ids"]==new["input_ids"]
        a,b = old["output_ids"],new["output_ids"]
        assert b[:len(a)]==a
        if a[-1]==151645:
            assert a==b
        count += 1
        continued += len(b)>len(a)
    prefix_checks[str(bias)] = {"matching_previous_prefixes":count,"continued_past_32":continued,
                               "previous_score":historical[f"a6_bias{bias}"]["score"]}
summaries["length_comparison"] = prefix_checks
report = {"summary":summaries,"scope":"96 fixed random questions excluded from previous A6 32-question comparison. EOS +2 after first token, 128-token generation cap. Existing matched W4A6 scales and CMC. These questions were previously evaluated only on the activation-disabled model.","rows":paired_rows}
(results/"eos-length128-audit-20261130.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(summaries,indent=2))
