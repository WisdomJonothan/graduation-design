"""Audit budget pilot coverage, paired gains and generation lengths."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


METHODS = ("uniform128", "shuffle", "pooled", "modality_equal")
COMPARISONS = (("pooled", "uniform128"), ("modality_equal", "uniform128"),
               ("modality_equal", "pooled"), ("modality_equal", "shuffle"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired(candidate, control, image_group, images, replicates=20000):
    delta = candidate - control
    count = np.bincount(image_group, minlength=images)
    changes = np.bincount(image_group, weights=delta, minlength=images)
    rng = np.random.default_rng(2)
    samples = []
    for start in range(0, replicates, 256):
        draws = rng.integers(0, images, size=(min(256, replicates - start), images))
        samples.extend(100 * changes[draws].sum(axis=1) / count[draws].sum(axis=1))
    return {"gain_pp": float(100 * delta.mean()), "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()), "image_bootstrap_95ci_pp": np.quantile(samples, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=(32, 128), required=True)
    args = parser.parse_args()
    scores, report = {}, {}
    reference = None
    for method in METHODS:
        label = f"{method}-{args.count}"
        folder = Path((args.work / f"{label}.done").read_text().strip())
        model_run = json.loads((folder / "done.json").read_text())
        plan = json.loads((folder / "evaluation-plan.json").read_text())
        manifest = json.loads((folder / "holdout_manifest.json").read_text())
        protocol = (model_run["width_map_sha256"], model_run["smoothing_sha256"], model_run["mapping_sha256"],
                    model_run["cmc"], model_run["rank_ratio"], model_run["scales_per_token"])
        common = (plan, manifest, protocol)
        if reference is None:
            reference = common
        if reference != common or model_run["method"] != method:
            raise RuntimeError(f"Protocol mismatch in {folder}")
        rows = read_jsonl(folder / "per_question_scores.jsonl")
        traces = read_jsonl(folder / "token_trace.jsonl")
        predictions = read_jsonl(folder / "predictions.jsonl")
        measure = json.loads((folder / "summary.json").read_text())["results"]["textvqa_val"]["exact_match,none"]
        expected = manifest["original_doc_ids"]
        assert [row["original_doc_id"] for row in rows] == expected
        assert [row["question_id"] for row in rows] == manifest["question_ids"]
        assert all(sorted(r["doc_id"] for r in stream) == list(range(args.count)) for stream in (rows, traces, predictions))
        assert all(r["failure"] is None for r in predictions)
        scores[method] = np.array([r["score"] for r in rows])
        assert np.isclose(scores[method].mean(), measure, atol=1e-10)
        lengths = [len(row["output_ids"]) for row in traces]
        report[method] = {"score": float(scores[method].mean() * 100), "median_tokens": median(lengths),
                          "max_length_hits": sum(size == model_run["max_new_tokens"] for size in lengths),
                          "peak_reserved_mib": model_run["peak_reserved_mib"], "seconds": model_run["seconds"]}
    image_ids = reference[0].get("image_ids")
    compare = None
    if image_ids is not None:
        assert len(image_ids) == args.count
        unique, grouping = np.unique(image_ids, return_inverse=True)
        compare = {f"{method} vs {control}": paired(scores[method], scores[control], grouping, len(unique))
                   for method, control in COMPARISONS}
    data = {"questions": args.count, "scores": report, "paired": compare,
            "scope": "Development questions at equal dynamic scale count. All evaluations use text permutations."}
    dest = args.work / f"pilot-{args.count}-paired.json"
    with dest.open("x") as out:
        json.dump(data, out, indent=2)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
