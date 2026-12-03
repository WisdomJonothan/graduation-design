"""Compare a conditional-width pilot with the already evaluated common width maps."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_budget_pilot import paired, read_jsonl


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit = read(args.work / "fit-population/widths.json")["methods"]["modality_equal"]
    if fit != read(args.work / "fit/widths.json")["methods"]["modality_equal"]:
        raise ValueError("The previously evaluated equal width map differs")
    folders = {"conditional": args.candidate, "modality_equal": args.work / "modality_equal-128.try1",
               "pooled": args.work / "population-pooled-128"}
    protocol_fields = ("dataset", "mode", "scales_per_token", "smoothing_sha256", "mapping_sha256",
                       "cmc", "rank_ratio", "dtype", "eos_bias", "max_new_tokens", "weight_loader")
    candidate = read(args.candidate / "done.json")
    protocol = {key: candidate[key] for key in protocol_fields}
    cmc_stats = read(args.work / "cmc-rank-replay.json")
    cmc_bytes = cmc_stats["stats"][str(candidate["rank_ratio"])]["bf16_runtime_bytes"]
    if candidate["cmc"] != cmc_stats["cmc"] or candidate["cmc_bf16_bytes"] != cmc_bytes:
        raise ValueError("The candidate changed the audited CMC checkpoint or size")
    plan = read(args.candidate / "evaluation-plan.json")
    manifest = read(args.candidate / "holdout_manifest.json")
    if candidate["scales_per_active_token_by_modality"] != dict.fromkeys(("image", "text"), 6552):
        raise ValueError("The candidate changed the per-token budget")
    count = len(plan["original_doc_ids"])
    images, grouping = np.unique(plan["image_ids"], return_inverse=True)
    if count != len(images) or count != 128:
        raise ValueError("The pilot must have one question per image across 128 images")
    vectors = {}
    lengths = {}
    for label, folder in folders.items():
        run = read(folder / "done.json")
        if run["method"] != label or protocol != {key: run[key] for key in protocol}:
            raise ValueError(f"Evaluation protocol differs in {folder}")
        if run.get("cmc_bf16_bytes", cmc_bytes) != cmc_bytes:
            raise ValueError(f"CMC size differs in {folder}")
        if read(folder / "evaluation-plan.json") != plan or read(folder / "holdout_manifest.json") != manifest:
            raise ValueError(f"Evaluation coverage differs in {folder}")
        if run["failures"] or read_jsonl(folder / "failures.jsonl"):
            raise RuntimeError(f"Failed questions in {folder}")
        rows = read_jsonl(folder / "per_question_scores.jsonl")
        if [r["original_doc_id"] for r in rows] != plan["original_doc_ids"]:
            raise ValueError(f"Question IDs differ in {folder}")
        if [r["question_id"] for r in rows] != plan["question_ids"]:
            raise ValueError(f"Dataset question IDs differ in {folder}")
        vector = np.array([r["score"] for r in rows])
        summary = read(folder / "summary.json")["results"]["textvqa_val"]["exact_match,none"]
        if not np.isclose(vector.mean(), summary, atol=1e-10):
            raise ValueError(f"Per-question scores differ from the official scorer in {folder}")
        vectors[label] = vector
        trace = read_jsonl(folder / "token_trace.jsonl")
        if sorted(r["doc_id"] for r in trace) != list(range(count)):
            raise ValueError(f"Generation traces differ in {folder}")
        n_tokens = np.array([len(r["output_ids"]) for r in trace])
        lengths[label] = {"median": float(np.median(n_tokens)),
                          "at_cap": int((n_tokens == run["max_new_tokens"]).sum())}
    result = {
        "scope": "Exploratory pilot on the prior TextVQA 128-image development comparison",
        "questions": count,
        "images": len(images),
        "protocol": {**protocol, "cmc_bf16_bytes": cmc_bytes},
        "scores": {label: float(vector.mean() * 100) for label, vector in vectors.items()},
        "conditional_minus": {label: paired(vectors["conditional"], vectors[label], grouping, len(images))
                              for label in ("pooled", "modality_equal")},
        "generated_tokens": lengths,
        "fast_decode_fixture": candidate.get("fast_decode", {}),
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
