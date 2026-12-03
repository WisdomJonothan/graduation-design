import json
import math
import statistics
from pathlib import Path

results = Path("results")

def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def collect(bias):
    collected = {}
    for part in (0,1):
        folder = results / f"full-a6-eos-{bias}-part{part}-20261130"
        manifest = json.loads((folder/"holdout_manifest.json").read_text())
        assert manifest["original_doc_ids"]==list(range(part*2500,(part+1)*2500))
        samples = json.loads((folder/"samples.json").read_text())["textvqa_val"]
        predictions = read_lines(folder/"predictions.jsonl")
        online = read_lines(folder/"per_question_scores.jsonl")
        traces = read_lines(folder/"token_trace.jsonl")
        assert len(samples)==len(predictions)==len(online)==2500
        token_map = {row["doc_id"]:row for row in traces}
        assert len(token_map)==len(traces)
        meta = json.loads((folder/"probe_metadata.json").read_text())
        assert meta["activation_bits"]==6 and meta["weight_bits"]==4 and meta["CMC_count"]==216
        official = json.loads((folder/"summary.json").read_text())["results"]["textvqa_val"]["exact_match,none"]
        assert abs(statistics.mean(row["exact_match"] for row in samples)-official)<1e-9
        for local,(sample,pred,scored) in enumerate(zip(samples,predictions,online)):
            original_id=part*2500+local
            assert sample["doc_id"]==pred["doc_id"]==scored["doc_id"]==local
            assert scored["original_doc_id"]==original_id
            assert sample["doc"]["question_id"]==scored["question_id"]==manifest["question_ids"][local]
            assert abs(scored["score"]-sample["exact_match"])<1e-9
            token=token_map.get(local)
            if pred["failure"] is None:
                assert token is not None
            if token is not None:
                assert token["eos_bias"]==bias and token["use_cache"] and token["effective_eos_id"]==151645
            collected[original_id]={"sample":sample,"prediction":pred,"trace":token}
    assert set(collected)==set(range(5000))
    assert len({row["sample"]["doc"]["question_id"] for row in collected.values()})==5000
    return collected

control,biased=collect(0),collect(2)
retry_folder=results/"full-a6-eos-oom787-retry-20261130"
retry_manifest=json.loads((retry_folder/"holdout_manifest.json").read_text())
assert retry_manifest["original_doc_ids"]==[787]
retry_samples=json.loads((retry_folder/"samples.json").read_text())["textvqa_val"]
retry_predictions=read_lines(retry_folder/"predictions.jsonl")
retry_traces=read_lines(retry_folder/"token_trace.jsonl")
assert len(retry_samples)==len(retry_predictions)==len(retry_traces)==1
assert retry_predictions[0]["failure"] is None
assert retry_samples[0]["doc"]==control[787]["sample"]["doc"]
assert retry_manifest["question_ids"]==[control[787]["sample"]["doc"]["question_id"]]
assert control[787]["prediction"]["failure"]["error"]=="OutOfMemoryError"
retry_score=json.loads((retry_folder/"summary.json").read_text())["results"]["textvqa_val"]["exact_match,none"]
assert abs(retry_score-retry_samples[0]["exact_match"])<1e-9
control[787]={"sample":retry_samples[0],"prediction":retry_predictions[0],"trace":retry_traces[0]}

summary={}
for name,run in [("original",control),("eos_plus2",biased)]:
    scores=[row["sample"]["exact_match"] for row in run.values()]
    traces=[row["trace"] for row in run.values() if row["trace"] is not None]
    lengths=[len(row["output_ids"]) for row in traces]
    summary[name]={
        "score":statistics.mean(scores)*100,"questions":5000,
        "positive_scores":sum(score>0 for score in scores),
        "failures":sum(row["prediction"]["failure"] is not None for row in run.values()),
        "eos":sum(row["output_ids"][-1]==151645 for row in traces),
        "at_cap":sum(length==128 for length in lengths),
        "median_length":statistics.median(lengths),
        "mean_length":statistics.mean(lengths),
    }
paired=[]
delta=[]
for doc_id in range(5000):
    a,b=control[doc_id],biased[doc_id]
    assert a["sample"]["doc"]==b["sample"]["doc"]
    score0,score2=a["sample"]["exact_match"],b["sample"]["exact_match"]
    delta.append(score2-score0)
    check=None
    if a["trace"] is not None and b["trace"] is not None:
        x,y=a["trace"],b["trace"]
        assert x["input_ids"]==y["input_ids"]
        seq0,seq2=x["output_ids"],y["output_ids"]
        check=(seq0[0]==seq2[0] and seq2[:-1]==seq0[:len(seq2)-1]
               and (seq2[-1]==151645 or seq2==seq0))
    paired.append({
        "doc_id":doc_id,"question_id":a["sample"]["doc"]["question_id"],
        "question":a["sample"]["doc"]["question"],"answers":a["sample"]["doc"]["answers"],
        "original":a["prediction"]["prediction"],"biased":b["prediction"]["prediction"],
        "score_original":score0,"score_biased":score2,
        "failure_original":a["prediction"]["failure"],"failure_biased":b["prediction"]["failure"],
        "prefix_consistent":check,
    })
summary["paired"]={
    "gain":statistics.mean(delta)*100,
    "improved":sum(value>0 for value in delta),
    "worsened":sum(value<0 for value in delta),
    "unchanged":sum(value==0 for value in delta),
    "gain_standard_error":statistics.stdev(delta)/math.sqrt(5000)*100,
    "prefix_consistent":sum(row["prefix_consistent"] is True for row in paired),
    "prefix_inconsistent":sum(row["prefix_consistent"] is False for row in paired),
}
report={
    "summary":summary,
    "recovery":{"original_doc_id":787,"initial_failure":"OutOfMemoryError","retry_folder":str(retry_folder),"raw_outputs_preserved":True},
    "scope":"Complete TextVQA validation5000. Two fixed2500 partitions per condition, original matched W4A6 scales and CMC, BF16 floating path, max_new_tokens128, greedy generation with KV cache. EOS +2 starts after first generated token. Development and previously inspected validation examples are included in this complete set.",
    "rows":paired,
}
destination=results/"full-a6-eos-final-audit-20261130.json"
temporary=destination.with_suffix(".json.tmp")
temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2))
temporary.replace(destination)
(results/"full-a6-eos-final-completed-20261130.txt").write_text("All four partitions completed and full5000 pairing audited.\n")
print(json.dumps(summary,indent=2))
