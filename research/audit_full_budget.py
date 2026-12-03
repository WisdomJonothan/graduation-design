"""Join frozen full-set outputs and compute the preregistered paired comparison."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from audit_budget_pilot import read_jsonl
from fit_widths import write_json
from queue_full_budget import GROUPS, PROJECT, WORK, read


def collect(source, specs, manifest, groups, questions):
    vectors, metadata = {}, {}
    for task in ("ocrbench", "textvqa"):
        outcome = WORK / f"{task}-budget-full-paired.json"
        if outcome.exists():
            continue
        relevant = [item for item in specs if item["task"] == task]
        if any(not (WORK / f"{spec['label']}.done").is_file() for spec in relevant):
            continue
        vectors = {key: [] for key in ("pooled", "modality_equal")}
        metadata = {key: [] for key in vectors}
        for spec in relevant:
            marker = read(WORK / f"{spec['label']}.done")
            directory = Path(marker["path"])
            assert marker["run"]["scales_per_token"] == manifest["scales_per_token"]
            assert marker["run"]["rank_ratio"] == manifest["cmc_rank"]
            values = source.load_scores(spec, directory, questions)
            assert len(values) == spec["n"]
            predicted = read_jsonl(directory / "predictions.jsonl")
            assert len(predicted) == spec["n"] and all(r["failure"] is None for r in predicted)
            lengths = [len(r["output_ids"]) for r in read_jsonl(directory / "token_trace.jsonl")]
            assert len(lengths) == len(predicted)
            metadata[spec["method"]].append({
                "folder": str(directory), "rows": len(values), "seconds": marker["run"]["seconds"],
                "max_new_token_caps": sum(n == 128 for n in lengths),
                "median_generated_tokens": float(np.median(lengths)),
                "peak_mib": marker["run"]["peak_reserved_mib"],
                "exact_fast_decode_fixture": marker["run"].get("fast_decode", {}).get("passed", False),
            })
            vectors[spec["method"]].extend(values)
        image_ids = groups[task]
        assert all(len(v) == len(image_ids) for v in vectors.values())
        difference = np.subtract(vectors["modality_equal"], vectors["pooled"])
        result = {"dataset": task, "n": len(image_ids), "images": len(set(image_ids)),
                  "scores": {m: float(100 * np.mean(v)) for m, v in vectors.items()},
                  "modality_equal_minus_pooled": source.paired(difference, image_ids),
                  "protocol": {k: manifest[k] for k in ("scales_per_token", "cmc_rank", "fit_dir")},
                  "execution": metadata}
        write_json(outcome, result)
        print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(GROUPS))
    import aggregate as source

    manifest = read(WORK / "full-registered.json")
    specs = manifest["tasks"]
    groups, questions = source.prepare()
    while True:
        collect(source, specs, manifest, groups, questions)
        text = WORK / "textvqa-budget-full-paired.json"
        ocr = WORK / "ocrbench-budget-full-paired.json"
        if text.exists() and ocr.exists():
            text_gain = read(text)["modality_equal_minus_pooled"]
            ocr_gain = read(ocr)["modality_equal_minus_pooled"]
            primary = manifest["primary_gate"]
            passed = (text_gain["gain_pp"] >= primary["text_gain_pp"]
                      and text_gain["image_bootstrap_95ci_pp"][0] > primary["text_ci95_lower_gt"]
                      and ocr_gain["gain_pp"] >= primary["ocr_diff_pp_min"])
            write_json(WORK / "full-primary-decision.json",
                       {"passed": passed, "thresholds": primary, "textvqa": text_gain, "ocrbench": ocr_gain})
            return
        failures = [path for path in WORK.glob("full-*.failed")
                    if not path.with_suffix(".selective-pending").exists()]
        if failures:
            raise RuntimeError("Some full-set tasks require repair: " + str(failures))
        if not args.wait:
            return
        time.sleep(180)


if __name__ == "__main__":
    main()


