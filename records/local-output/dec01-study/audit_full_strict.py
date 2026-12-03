"""Audit finished OCRBench and TextVQA runs against paired release-code baselines."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(path, obj):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    partial.replace(path)


def indexed(records, key, size):
    result = {int(item[key]): item for item in records}
    assert len(result) == len(records) == size
    return result


def audit_ocr(root, results):
    target = root / "strict-ocr1000"
    if not (target / "summary.json").exists():
        return
    refs = {"strict": target, "native": results / "author-w4a4-cmc-full",
            "bf16": results / "author-bf16-continuation-full"}
    data = {label: indexed(read(path / "samples.json")["ocrbench"], "doc_id", 1000)
            for label, path in refs.items()}
    categories = defaultdict(list)
    all_rows = []
    for doc_id in range(1000):
        first = data["strict"][doc_id]["doc"]
        assert all(dataset[doc_id]["doc"] == first for dataset in data.values())
        row = {label: int(dataset[doc_id]["ocrbench_accuracy"]["score"]) for label, dataset in data.items()}
        categories[first["question_type"]].append(row)
        all_rows.append(row)
    def summarize(group):
        return {"n": len(group), **{label: 100 * np.mean([row[label] for row in group]) for label in refs}}
    overall = summarize(all_rows)
    for label, path in refs.items():
        official = read(path / "summary.json")["results"]["ocrbench"]["ocrbench_accuracy,none"]
        assert np.isclose(overall[label] / 100, official)
    token_traces = lines(target / "token_trace.jsonl")
    errors = lines(target / "failures.jsonl")
    assert {r["doc_id"] for r in token_traces} | {r["doc_id"] for r in errors} == set(range(1000))
    save(root / "ocr-paired-report.json", {"overall": overall, "categories":
         {name: summarize(rows) for name, rows in categories.items()}, "strict_failures": len(errors),
         "strict_at_cap": sum(len(x["output_ids"]) == 128 for x in token_traces)})


def audit_text(root, results):
    paths = [root / f"strict-text-part{i}" for i in range(4)]
    if not all((p / "summary.json").exists() for p in paths):
        return
    scores, urls, question_by_index = {}, {}, {}
    all_ids = []
    failures = at_cap = 0
    for path in paths:
        manifest = read(path / "holdout_manifest.json")
        plan = read(path / "evaluation-plan.json")
        ids = manifest["original_doc_ids"]
        assert ids == plan["original_doc_ids"] and len(ids) == 1250
        all_ids.extend(ids)
        records = indexed(read(path / "samples.json")["textvqa_val"], "doc_id", 1250)
        raw = indexed(lines(path / "per_question_scores.jsonl"), "doc_id", 1250)
        for n, source in enumerate(ids):
            sample = records[n]
            key = sample["doc"]["question_id"]
            assert key not in scores and key == manifest["question_ids"][n] == raw[n]["question_id"]
            assert source == raw[n]["original_doc_id"] and raw[n]["score"] == sample["exact_match"]
            scores[key] = sample["exact_match"]
            urls[key] = sample["doc"]["flickr_original_url"]
            question_by_index[source] = key
        shard_score = read(path / "summary.json")["results"]["textvqa_val"]["exact_match,none"]
        assert np.isclose(shard_score, np.mean([r["exact_match"] for r in records.values()]))
        errors = lines(path / "failures.jsonl")
        traces = lines(path / "token_trace.jsonl")
        assert {r["doc_id"] for r in traces} | {r["doc_id"] for r in errors} == set(range(1250))
        failures += len(errors)
        at_cap += sum(len(r["output_ids"]) == 128 for r in traces)
    assert len(set(scores)) == 5000 and sorted(all_ids) == list(range(5000))
    report = {"questions": 5000, "unique_images": len(set(urls.values())), "strict": 100 * np.mean(list(scores.values())),
              "strict_failures": failures, "strict_at_cap": at_cap, "paired": {}}
    native = read(results / "author-textvqa-w4a4-full" / "partial_summary_1200.json")
    assert native["doc_ids"] == list(range(1200))
    prefix = [scores[question_by_index[i]] for i in native["doc_ids"]]
    report["matched_original_w4a4_prefix"] = {"n": len(prefix), "strict": 100 * np.mean(prefix),
        "native": native["metrics"]["w4a4"]["percent"], "strict_positive": int(np.count_nonzero(prefix)),
        "selection": native["selection"]}
    remaining = read(root / "remaining-image-plan.json")
    keys = [question_by_index[i] for i in remaining["original_doc_ids"]]
    assert keys == remaining["question_ids"]
    assert len({urls[k] for k in keys}) == remaining["image_count"]
    unseen = {"questions": len(keys), "images": remaining["image_count"],
              "strict": 100 * np.mean([scores[k] for k in keys])}
    report["outside_registered_w4a4_development_and_confirmation_images"] = unseen
    for label in ["fp16", "bf16", "w4a8"]:
        path = results / f"author-textvqa-{label}-full"
        ref = {r["doc"]["question_id"]: r for r in read(path / "samples.json")["textvqa_val"]}
        assert set(scores) == set(ref)
        unseen[label] = 100 * np.mean([ref[k]["exact_match"] for k in keys])
        clusters = defaultdict(list)
        for k, val in scores.items():
            assert ref[k]["doc"]["flickr_original_url"] == urls[k]
            clusters[urls[k]].append(val - ref[k]["exact_match"])
        total = np.array([sum(lst) for lst in clusters.values()])
        counts = np.array([len(lst) for lst in clusters.values()])
        rng = np.random.default_rng(20261202)
        draws = []
        for _ in range(100):
            ix = rng.integers(0, len(total), (200, len(total)))
            draws.extend(100 * total[ix].sum(axis=1) / counts[ix].sum(axis=1))
        report["paired"][label] = {"control": 100 * np.mean([r["exact_match"] for r in ref.values()]),
            "gain_pp": 100 * sum(total) / sum(counts),
            "cluster_bootstrap_95ci_pp": np.quantile(draws, [0.025, 0.975]).tolist()}
    save(root / "textvqa-paired-report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    audit_ocr(args.root, args.results)
    audit_text(args.root, args.results)
