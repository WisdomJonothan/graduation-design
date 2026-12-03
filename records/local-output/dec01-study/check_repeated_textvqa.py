"""Compare the same W4A4 questions between the pilots and a partitioned full run."""
import argparse
import json
from pathlib import Path


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def outputs(base):
    ids = json.loads((base / "holdout_manifest.json").read_text())["question_ids"]
    preds = {r["doc_id"]: r for r in load_rows(base / "predictions.jsonl")}
    traces = {r["doc_id"]: r for r in load_rows(base / "token_trace.jsonl")}
    scores = {r["doc_id"]: r for r in load_rows(base / "per_question_scores.jsonl")}
    assert len(set(ids)) == len(ids) == len(scores) == len(preds)
    result = {}
    for i, qid in enumerate(ids):
        assert qid == scores[i]["question_id"]
        failed = preds[i].get("failure") is not None
        t = traces.get(i)
        assert failed or t is not None
        result[qid] = {"prompt": t["input_ids"] if t else None, "generated": t["output_ids"] if t else None,
                       "prediction": preds[i]["prediction"], "score": scores[i]["score"], "failed": failed}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("full", type=Path)
    p.add_argument("pilots", type=Path, nargs=2)
    args = p.parse_args()
    seen = {}
    for pilot in args.pilots:
        records = outputs(pilot)
        assert seen.keys().isdisjoint(records)
        seen.update(records)
    assert len(seen) == 160
    checked, mismatches, completed = [], [], []
    for part in sorted(args.full.glob("strict-text-part[0-3]")):
        if not (part / "summary.json").exists():
            continue
        completed.append(part.name)
        for qid, record in outputs(part).items():
            if qid not in seen:
                continue
            checked.append(qid)
            different = [key for key in record if record[key] != seen[qid][key]]
            if different:
                mismatches.append({"question_id": qid, "fields": different, "partition": part.name})
    assert len(set(checked)) == len(checked)
    if len(completed) == 4:
        assert len(checked) == 160
    report = {"partitions": completed, "matched_questions": len(checked), "checked_question_ids": checked,
              "mismatches": mismatches, "compared": ["prompt IDs", "generated IDs", "prediction", "failure", "score"]}
    output = args.full / "pilot-repeat-audit.json"
    partial = output.with_suffix(".tmp")
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(output)
    print(f"{len(completed)} finished partitions, {len(checked)} repeat items, {len(mismatches)} disagreements")


if __name__ == "__main__":
    main()
