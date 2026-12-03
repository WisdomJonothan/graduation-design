"""Rerun only failed TextVQA rows and merge their official per-question scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev

from audit_budget_pilot import read_jsonl
from fit_widths import write_json


def failed_local_rows(path):
    return {r["doc_id"] for r in read_jsonl(path / "predictions.jsonl") if r["failure"] is not None}


def prepare(primary, output):
    ids = json.loads((primary / "evaluation-plan.json").read_text())["original_doc_ids"]
    failed = failed_local_rows(primary)
    if not failed:
        raise RuntimeError("No failed questions to retry")
    selected = [ids[i] for i in sorted(failed)]
    assert len(selected) == len(set(selected))
    with output.open("x") as stream:
        json.dump({"original_doc_ids": selected, "scope": "Retry only the recorded failed official questions."}, stream)


def read_records(path):
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    return json.loads(path.read_text())["textvqa_val"]


def repaired_records(primary, retry, file, fix_ids, expected):
    initial = {int(row["doc_id"]): row for row in read_records(primary / file)}
    corrected = {fix_ids[int(row["doc_id"])]: {**row, "doc_id": fix_ids[int(row["doc_id"])]}
                 for row in read_records(retry / file)}
    assert set(corrected) == set(fix_ids)
    initial.update(corrected)
    assert set(initial) == set(range(expected))
    ordered = [initial[i] for i in range(expected)]
    return ordered


def merge(primary, retry, output):
    original_plan = json.loads((primary / "evaluation-plan.json").read_text())["original_doc_ids"]
    retry_plan = json.loads((retry / "evaluation-plan.json").read_text())["original_doc_ids"]
    initial_count = len(read_jsonl(primary / "predictions.jsonl"))
    expected = len(original_plan)
    assert initial_count == expected and retry_plan == [original_plan[i] for i in sorted(failed_local_rows(primary))]
    fix_ids = [original_plan.index(i) for i in retry_plan]
    assert not failed_local_rows(retry)
    parent = json.loads((primary / "budget-run.json").read_text())
    completion = json.loads((retry / "done.json").read_text())
    keys = ("method", "fit", "dataset", "mode", "scales_per_token", "width_map_sha256",
            "smoothing_sha256", "mapping_sha256", "cmc", "rank_ratio", "dtype", "eos_bias", "max_new_tokens")
    assert all(parent[k] == completion[k] for k in keys)
    files = ("predictions.jsonl", "per_question_scores.jsonl", "token_trace.jsonl", "samples.json")
    outputs = {f: repaired_records(primary, retry, f, fix_ids, expected) for f in files}
    assert all(r["failure"] is None for r in outputs["predictions.jsonl"])
    scored = outputs["per_question_scores.jsonl"]
    manifest = json.loads((primary / "holdout_manifest.json").read_text())
    assert [r["original_doc_id"] for r in scored] == original_plan == manifest["original_doc_ids"]
    assert [r["question_id"] for r in scored] == manifest["question_ids"]
    values = [r["score"] for r in scored]
    assert all(v == row["exact_match"] for v, row in zip(values, outputs["samples.json"]))
    metric = json.loads((primary / "summary.json").read_text())
    metric["results"]["textvqa_val"].update({"exact_match,none": mean(values),
        "exact_match_stderr,none": stdev(values) / math.sqrt(len(values))})
    artifact = {"primary": str(primary), "retry": str(retry), "corrected_original_doc_ids": retry_plan,
                "initial_predictions_sha256": hashlib.sha256((primary / "predictions.jsonl").read_bytes()).hexdigest(),
                "retry_predictions_sha256": hashlib.sha256((retry / "predictions.jsonl").read_bytes()).hexdigest()}
    metric["matched_retry"] = artifact
    output.mkdir(parents=True, exist_ok=False)
    for file, rows in outputs.items():
        if file.endswith(".jsonl"):
            with (output / file).open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            write_json(output / file, {"textvqa_val": rows})
    for file in ("holdout_manifest.json", "evaluation-plan.json", "budget-run.json"):
        shutil.copyfile(primary / file, output / file)
    (output / "failures.jsonl").touch(exist_ok=False)
    write_json(output / "summary.json", metric)
    elapsed = (primary / "summary.json").stat().st_mtime - (primary / "budget-run.json").stat().st_mtime
    result = {**parent, "failures": 0, "seconds": elapsed + completion["seconds"], "peak_reserved_mib": None,
              "repaired": artifact, "timing_scope": "Two attempts, primary wall time reconstructed from output mtime"}
    write_json(output / "done.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    plan = sub.add_parser("prepare")
    plan.add_argument("primary", type=Path)
    plan.add_argument("output", type=Path)
    combine = sub.add_parser("merge")
    combine.add_argument("primary", type=Path)
    combine.add_argument("retry", type=Path)
    combine.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.primary, args.output)
    else:
        merge(args.primary, args.retry, args.output)


if __name__ == "__main__":
    main()
