import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(fp16, bf16):
    predictions = read_lines(fp16 / "predictions.jsonl")
    failures = read_lines(fp16 / "failures.jsonl")
    assert len(predictions) == 5000
    assert [p["failure"] for p in predictions if p["failure"]] == failures
    failed_ids = {p["doc_id"] for p in failures}
    assert len(failed_ids) == len(failures)
    all_scores = []
    settings = []
    for directory, dtype in ((fp16, "torch.float16"), (bf16, "torch.bfloat16")):
        samples = read(directory / "samples.json")["textvqa_val"]
        summary = read(directory / "summary.json")
        assert summary["execution"]["dtype"] == dtype
        task = summary["configs"]["textvqa_val"]
        execution = summary["execution"]
        settings.append({
            "model": execution["model"], "dataset_revision": execution["dataset_revision"],
            "attention": execution["attention"], "dataset_kwargs": task["dataset_kwargs"],
            "split": task["test_split"], "generation": task["generation_kwargs"],
            "task_prompt": task["lmms_eval_specific_kwargs"],
            "fewshot": task["num_fewshot"], "limit": summary["config"]["limit"],
        })
        assert len(samples) == len({s["doc"]["question_id"] for s in samples}) == 5000
        assert abs(mean(s["exact_match"] for s in samples) - summary["results"]["textvqa_val"]["exact_match,none"]) < 1e-9
        all_scores.append(sorted(samples, key=lambda s: s["doc_id"]))
    assert settings[0] == settings[1]
    rows = []
    image_failures = defaultdict(list)
    image_diffs = defaultdict(list)
    for idx, (fp, bf, prediction) in enumerate(zip(*all_scores, predictions)):
        assert fp["doc_id"] == bf["doc_id"] == prediction["doc_id"] == idx
        assert fp["doc"]["question_id"] == bf["doc"]["question_id"]
        assert fp["doc"]["question"] == bf["doc"]["question"]
        if idx in failed_ids:
            assert prediction["prediction"] == "" and fp["exact_match"] == 0
        rows.append((fp["exact_match"], bf["exact_match"], idx in failed_ids))
        image_failures[bf["doc"]["flickr_original_url"]].append(idx in failed_ids)
        image_diffs[bf["doc"]["flickr_original_url"]].append(bf["exact_match"] - fp["exact_match"])
    diff = [b - f for f, b, _ in rows]
    mean_diff = mean(diff)
    clusters = len(image_diffs)
    centered_ss = sum((sum(d) - len(d) * mean_diff) ** 2 for d in image_diffs.values())
    clustered_se = math.sqrt(centered_ss * clusters / (clusters - 1)) / len(diff)
    return {
        "count": len(rows),
        "fp16_score": round(100 * mean(f for f, _, _ in rows), 6),
        "bf16_score": round(100 * mean(b for _, b, _ in rows), 6),
        "bf16_minus_fp16": round(100 * mean(diff), 6),
        "bf16_minus_fp16_image_clustered_approx_95ci": [
            round(100 * (mean_diff - 1.96 * clustered_se), 6),
            round(100 * (mean_diff + 1.96 * clustered_se), 6),
        ],
        "failed_in_fp16": Counter(e["error"] for e in failures),
        "gap_contribution_fp16_failed_questions_points": round(100 * sum((b - f) for f, b, failed in rows if failed) / len(rows), 6),
        "gap_contribution_remaining_questions_points": round(100 * sum((b - f) for f, b, failed in rows if not failed) / len(rows), 6),
        "fp16_higher": sum(x < 0 for x in diff),
        "fp16_lower": sum(x > 0 for x in diff),
        "images": len(image_failures),
        "images_with_any_failure": sum(any(status) for status in image_failures.values()),
        "images_with_two_questions": sum(len(status) == 2 for status in image_failures.values()),
        "images_both_questions_failed": sum(len(status) == 2 and all(status) for status in image_failures.values()),
        "images_one_of_two_questions_failed": sum(len(status) == 2 and sum(status) == 1 for status in image_failures.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fp16", type=Path)
    parser.add_argument("bf16", type=Path)
    args = parser.parse_args()
    result = run(args.fp16, args.bf16)
    print(json.dumps(result, ensure_ascii=False, indent=2))
