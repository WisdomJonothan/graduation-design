import hashlib
import json
import statistics
from pathlib import Path

results = Path("results")
scan_dir = results / "answer-position/a6-background-layer-scan"
scan_path = scan_dir / "sensitivity_summary.json"
scan = json.loads(scan_path.read_text())
assert scan["samples"] == 8 and len(scan["layers"]) == 36
scan_rows = []
for doc_id in range(8):
    row = json.loads((scan_dir / f"scan-{doc_id}.json").read_text())
    scan_rows.append(row)
    assert row["doc_id"] == doc_id
    assert [item["layer"] for item in row["layers"]] == list(range(36))
    assert all(item["kl_to_bf16"] >= -1e-5 for item in row["layers"])
ranking = sorted(scan["layers"], key=lambda row: (row["median_kl_increase_vs_a6"], row["layer"]))
selected = sorted(row["layer"] for row in ranking[:9])
assert len(set(selected)) == 9
leave_one_out_overlap = []
for omitted in range(8):
    subset = [row for i,row in enumerate(scan_rows) if i != omitted]
    ordered = sorted(range(36), key=lambda i: (
        statistics.median(row["layers"][i]["kl_change_vs_a6"] for row in subset), i))
    leave_one_out_overlap.append(len(set(ordered[:9]) & set(selected)))


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def read_run(name):
    path = results / name
    meta = json.loads((path / "probe_metadata.json").read_text())
    manifest = json.loads((path / "holdout_manifest.json").read_text())
    scores = json.loads((path / "samples.json").read_text())["textvqa_val"]
    official = json.loads((path / "summary.json").read_text())["results"]["textvqa_val"]["exact_match,none"]
    predictions = read_lines(path / "predictions.jsonl")
    tokens = read_lines(path / "token_trace.jsonl")
    assert len(scores) == len(predictions) == len(tokens) == 32
    assert all(row["failure"] is None for row in predictions)
    assert not (path / "failures.jsonl").read_text().strip()
    assert abs(statistics.mean(row["exact_match"] for row in scores) - official) < 1e-9
    for i, (score, pred, token) in enumerate(zip(scores, predictions, tokens)):
        assert score["doc_id"] == pred["doc_id"] == i
        assert score["doc"]["question_id"] == manifest["question_ids"][i]
        assert token["eos_bias"] == 2 and token["use_cache"] and token["effective_eos_id"] == 151645
        assert 1 <= len(token["output_ids"]) <= 32
    return meta, manifest, scores, predictions, tokens

names = {
    "all_a6": "mixed-eos-0-20261130",
    "previous_9": "mixed-eos-9-20261130",
    "reranked_9": "mixed-eos-reranked-9-20261130",
}
runs = {label: read_run(name) for label, name in names.items()}
assert all(run[1] == runs["all_a6"][1] for run in runs.values())
assert runs["reranked_9"][0]["a4_layers"] == selected
old_layers = runs["previous_9"][0]["a4_layers"]
assert len(old_layers) == 9 and not runs["all_a6"][0]["a4_layers"]
bf16 = read_lines(results / "activation-bits-bf16-20261130/token_trace.jsonl")

rows = []
summary = {}
for label, (_, manifest, scores, predictions, tokens) in runs.items():
    assert all(a["input_ids"] == b["input_ids"] for a,b in zip(bf16,tokens))
    assert all(a["doc"] == b["doc"] for a,b in zip(scores,runs["all_a6"][2]))
    group = []
    for i, (score, pred, token) in enumerate(zip(scores, predictions, tokens)):
        output = token["output_ids"]
        group.append({
            "group": label, "doc_id": manifest["original_doc_ids"][i],
            "question_id": manifest["question_ids"][i], "question": score["doc"]["question"],
            "answers": score["doc"]["answers"], "prediction": pred["prediction"],
            "score": score["exact_match"], "length": len(output), "ends_eos": output[-1] == 151645,
            "first_token_matches_bf16": output[0] == bf16[i]["output_ids"][0],
        })
    rows.extend(group)
    summary[label] = {
        "score": statistics.mean(row["score"] for row in group) * 100,
        "positive": sum(row["score"] > 0 for row in group),
        "eos": sum(row["ends_eos"] for row in group),
        "cap": sum(row["length"] == 32 for row in group),
        "first_token_matches": sum(row["first_token_matches_bf16"] for row in group),
        "median_length": statistics.median(row["length"] for row in group),
    }
delta = [a["exact_match"]-b["exact_match"] for a,b in zip(runs["reranked_9"][2],runs["previous_9"][2])]
report = {
    "summary": summary, "previous_layers": old_layers, "reranked_layers": selected,
    "overlap": sorted(set(old_layers) & set(selected)),
    "reranked_vs_previous": {"score_gain": statistics.mean(delta) * 100,
                              "improved": sum(x > 0 for x in delta), "worsened": sum(x < 0 for x in delta)},
    "scan_leave_one_out_overlap": leave_one_out_overlap,
    "ranking_sha256": hashlib.sha256(scan_path.read_bytes()).hexdigest(),
    "scope": "8 development questions for ranking, 32 reused comparison questions for validation; EOS +2 after first generated token for all groups. A4 denotes runtime activation quantizer changes on matched W4A6.",
    "rows": rows,
}
(results / "reranked-mixed-audit-20261130.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in report.items() if k != "rows"},indent=2))
