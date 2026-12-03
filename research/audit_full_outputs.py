"""Explain the matched half-scale OCRBench and TextVQA scores from saved outputs."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from lmms_eval.tasks._task_utils.vqa_eval_metric import EvalAIAnswerProcessor

from audit_budget_pilot import read_jsonl
from fit_widths import write_json
from queue_full_budget import GROUPS, WORK, read


METHODS = ("modality_equal", "pooled")


def directory(method, suffix):
    return Path(read(WORK / f"full-{method}-{suffix}.done")["path"])


def text_summary(image_ids, paired):
    normalizer = EvalAIAnswerProcessor()
    answers, first, capped, official, oracle = {}, {}, {}, {}, {}
    for method in METHODS:
        scored, rows, tokens = [], [], []
        for part in range(4):
            folder = directory(method, f"text-part{part}")
            assert not (folder / "failures.jsonl").read_text().strip()
            scored.extend(read_jsonl(folder / "per_question_scores.jsonl"))
            rows.extend(sorted(read(folder / "samples.json")["textvqa_val"], key=lambda s: s["doc_id"]))
            tokens.extend(sorted(read_jsonl(folder / "token_trace.jsonl"), key=lambda r: r["doc_id"]))
        assert len(scored) == len(rows) == len(tokens) == len(image_ids)
        assert [r["original_doc_id"] for r in scored] == list(range(len(image_ids)))
        answers[method] = [(r["doc"]["question_id"], tuple(r["doc"]["answers"])) for r in rows]
        first[method] = [t["output_ids"][0] if t["output_ids"] else None for t in tokens]
        capped[method] = np.array([len(t["output_ids"]) == 128 for t in tokens])
        official[method] = np.array([r["score"] for r in scored])
        candidates = []
        for row, score in zip(rows, official[method]):
            truth = Counter(normalizer(a) for a in row["doc"]["answers"])
            assert sum(truth.values()) == 10

            def credit(text):
                k = truth[text]
                return (k * min(1, (k - 1) / 3) + (10 - k) * min(1, k / 3)) / 10

            response, = row["filtered_resps"]
            norm = normalizer(response)
            assert abs(credit(norm) - score) < 1e-9
            words = norm.split()
            limit = min(len(words), max(len(a.split()) for a in truth))
            candidates.append(max([float(score), *(credit(" ".join(words[:j])) for j in range(1, limit + 1))]))
        oracle[method] = np.array(candidates)
    equal, pooled = METHODS
    assert answers[equal] == answers[pooled]
    same = np.array([a == b for a, b in zip(first[equal], first[pooled])])
    any_cap = capped[equal] | capped[pooled]
    delta = official[equal] - official[pooled]
    return {"n": len(image_ids), "first_generated_token_same": int(same.sum()),
            "hit_128_token_cap": {m: int(capped[m].sum()) for m in METHODS},
            "reference_prefix_selection": {m: 100 * float(oracle[m].mean()) for m in METHODS},
            "prefix_metric_gap": paired(oracle[equal] - oracle[pooled], image_ids),
            "gain_contribution_pp_on_same_first_token": 100 * float(delta[same].sum()) / len(delta),
            "gain_contribution_pp_on_either_capped": 100 * float(delta[any_cap].sum()) / len(delta)}


def ocr_summary():
    equal, pooled = [sorted(read(directory(m, "ocrbench") / "samples.json")["ocrbench"],
                            key=lambda r: r["doc_id"]) for m in METHODS]
    categories = defaultdict(list)
    assert len(equal) == len(pooled) == 1000
    for i, (a, b) in enumerate(zip(equal, pooled)):
        assert a["doc_id"] == b["doc_id"] == i and a["doc"] == b["doc"]
        categories[a["doc"]["question_type"]].append((a["ocrbench_accuracy"]["score"], b["ocrbench_accuracy"]["score"]))
    return {key: {"n": len(values), "equal_correct": int(sum(a for a, _ in values)),
                  "pooled_correct": int(sum(b for _, b in values))}
            for key, values in sorted(categories.items())}


def main():
    sys.path.insert(0, str(GROUPS))
    from aggregate import paired, prepare

    path = WORK / "fixed-budget-output-audit.json"
    if path.exists():
        raise FileExistsError(path)
    groups, _ = prepare()
    report = {
        "scope": "Exploratory checks of matched 6,552-scale predictions. Prefix selection uses the annotations",
        "textvqa": text_summary(groups["textvqa"], paired),
        "ocrbench_by_question_type": ocr_summary(),
    }
    write_json(path, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
