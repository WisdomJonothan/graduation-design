"""Audit four frozen full-task CMC allocations with six exploratory paired contrasts."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clustered_difference(a, b, image_ids):
    images, inverse = np.unique(np.asarray(image_ids), return_inverse=True)
    delta = a - b
    numerator = np.bincount(inverse, weights=delta)
    denominator = np.bincount(inverse)
    rng = np.random.default_rng(2)
    draws = np.empty(20000)
    for start in range(0, len(draws), 200):
        choice = rng.integers(len(images), size=(min(200, len(draws)-start), len(images)))
        draws[start:start+len(choice)] = 100 * numerator[choice].sum(1) / denominator[choice].sum(1)
    return {"gain_pp": float(100*delta.mean()), "wins": int((delta>0).sum()),
            "losses": int((delta<0).sum()),
            "image_bootstrap_95ci_pp": np.quantile(draws, [.025, .975]).tolist(),
            "six_comparison_bonferroni_99_1667ci_pp":
                np.quantile(draws, [.05/12, 1-.05/12]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    sys.path[:0] = [str(work.parent/"masquant-full-groups-20261201"), str(work)]
    from aggregate import prepare, load_scores

    assert (work/"spectral-full-stage/spectral-full-paired.json").is_file()
    groups, questions = prepare()
    methods = {"uniform05": "rank05-full", "fitted": "adaptive-full",
               "shuffled": "shuffle-full", "spectral": "spectral-full"}
    report = {"scope": "Exploratory four-method full comparison; spectral was added after its pilot. "
                       "The original fitted-vs-uniform registered comparison remains separately archived.",
              "cmc_bf16_bytes_each": 262545408, "dynamic_scales_per_token_each": 13104,
              "bootstrap": {"seed": 2, "draws": 20000, "unit": "image",
                            "intervals": "percentile; separate task families of six contrasts"},
              "tasks": {}, "sources": {}}
    keys = ("method", "dataset", "mode", "scales_per_token", "smoothing_sha256",
            "mapping_sha256", "cmc", "rank_ratio", "cmc_bf16_bytes", "dtype", "eos_bias", "max_new_tokens")
    for task, image_ids in groups.items():
        parts = ["ocrbench"] if task == "ocrbench" else [f"text-part{i}" for i in range(4)]
        vectors, reference_docs, reference_protocols = {}, None, None
        for method, prefix in methods.items():
            values, docs, protocols = [], [], []
            for part in parts:
                folder = work/f"{prefix}-{part}"
                done = json.loads((folder/"done.json").read_text())
                assert done["cmc_bf16_bytes"] == 262545408
                assert done["scales_per_token"] == 13104 and done["rank_ratio"] == .05
                assert not (folder/"failures.jsonl").read_text().strip()
                protocols.append({key: done[key] for key in keys})
                rows = json.loads((folder/"samples.json").read_text())["ocrbench" if task=="ocrbench" else "textvqa_val"]
                rows.sort(key=lambda row: row["doc_id"])
                docs.extend(row["doc"] for row in rows)
                values.extend(load_scores({"task": task}, folder, questions))
                for filename in ("done.json", "samples.json", "per_question_scores.jsonl"):
                    path = folder/filename
                    if path.exists():
                        report["sources"][str(path)] = digest(path)
            if reference_docs is None:
                reference_docs, reference_protocols = docs, protocols
            assert docs == reference_docs, (task, method, "documents differ")
            assert protocols == reference_protocols, (task, method, "protocol differs")
            vectors[method] = np.asarray(values, dtype=float)
        assert all(len(v)==len(image_ids) for v in vectors.values())
        contrasts = {f"{a} minus {b}": clustered_difference(vectors[a], vectors[b], image_ids)
                     for a,b in itertools.combinations(methods, 2)}
        report["tasks"][task] = {"n": len(image_ids), "images": len(set(image_ids)),
                                 "scores": {name: float(100*v.mean()) for name,v in vectors.items()},
                                 "paired": contrasts, "matched_protocols": reference_protocols}
    path = work/"cmc-four-methods-full-paired.json"
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)
    print(json.dumps({task: {"scores": data["scores"], "paired": data["paired"]}
                      for task,data in report["tasks"].items()}), flush=True)


if __name__ == "__main__":
    main()
