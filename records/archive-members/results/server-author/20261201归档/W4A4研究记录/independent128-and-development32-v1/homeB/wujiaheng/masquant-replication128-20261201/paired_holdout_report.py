"""Reconcile frozen image-disjoint TextVQA results with full-run references."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan_path = args.holdout / "plan.json"
    plan = json.loads(plan_path.read_text())
    ids = plan["question_ids"]
    docs = plan["original_doc_ids"]
    images = plan["image_ids"]
    assert len(set(ids)) == len(set(images)) == len(set(docs)) == 128
    scores = {}
    report = {"manifest_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
              "questions": len(ids), "scores": {}, "comparisons": {}}
    for label in ["bf16", "fp16", "w4a8"]:
        source = args.results / f"author-textvqa-{label}-full" / "samples.json"
        records = json.loads(source.read_text())["textvqa_val"]
        assert len(records) == 5000
        by_id = {r["doc"]["question_id"]: r for r in records}
        selected = [by_id[i] for i in ids]
        assert [r["doc_id"] for r in selected] == docs
        assert [r["doc"]["flickr_original_url"] for r in selected] == images
        scores[label] = np.array([r["exact_match"] for r in selected], dtype=float)
    methods = ["native", "calA8-per-token", "rtn-rotation", "rotate-calA4-bound7",
               "calA8-group64", "calA8-shared", "calA8-modal"]
    for label in methods:
        base = args.holdout / label
        if not (base / "summary.json").is_file():
            continue
        selected = rows(base / "per_question_scores.jsonl")
        assert [r["question_id"] for r in selected] == ids
        assert [r["original_doc_id"] for r in selected] == docs
        scores[label] = np.array([r["score"] for r in selected], dtype=float)
        result = json.loads((base / "summary.json").read_text())["results"]["textvqa_val"]
        assert np.isclose(scores[label].mean(), result["exact_match,none"])
        traces = rows(base / "token_trace.jsonl")
        failures = rows(base / "failures.jsonl")
        assert len({r["doc_id"] for r in traces} | {r["doc_id"] for r in failures}) == 128
        lengths = [len(r["output_ids"]) for r in traces]
        report["scores"][label] = {"failure_count": len(failures),
                                   "at_128_token_limit": lengths.count(128),
                                   "mean_generated_tokens_on_traced_items": float(np.mean(lengths))}
    for label, values in scores.items():
        report["scores"].setdefault(label, {}).update(
            points=round(100 * values.mean(), 5), positive=int((values > 0).sum()))
    indices = np.random.default_rng(20261202).integers(0, len(ids), (20000, len(ids)))
    for candidate, control in [("rotate-calA4-bound7", "native"),
                               ("calA8-modal", "calA8-group64"), ("calA8-modal", "calA8-shared"),
                               ("calA8-group64", "calA8-per-token"),
                               ("rotate-calA4-bound7", "bf16"), ("calA8-modal", "bf16")]:
        if candidate in scores and control in scores:
            diff = (scores[candidate] - scores[control]) * 100
            report["comparisons"][f"{candidate} vs {control}"] = {
                "gain_pp": float(diff.mean()), "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()), "paired_image_bootstrap_95ci_pp":
                np.quantile(diff[indices].mean(axis=1), [0.025, 0.975]).tolist()}
    report["items"] = [dict(question_id=q, original_doc_id=docs[n], image=images[n],
                            scores={name: float(values[n]) for name, values in scores.items()})
                       for n, q in enumerate(ids)]
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
