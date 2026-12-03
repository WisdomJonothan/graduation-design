"""Attribute paired TextVQA and OCRBench differences to outputs and question types."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    variants = {"modal": "calA8-modal", "text": "text-order"}
    result = {}
    ocr = {}
    for kind, name in variants.items():
        path = args.groups / f"{name}-ocrbench.try1"
        ocr[kind] = sorted(json.loads((path / "samples.json").read_text())["ocrbench"], key=lambda r: r["doc_id"])
        assert [r["doc_id"] for r in ocr[kind]] == list(range(1000))
        assert not rows(path / "failures.jsonl")
    ocr_sections = defaultdict(list)
    for a, b in zip(ocr["modal"], ocr["text"]):
        assert a["doc"] == b["doc"]
        category = a["doc"]["question_type"]
        ocr_sections[category].append((a["ocrbench_accuracy"]["score"], b["ocrbench_accuracy"]["score"]))
    result["ocrbench"] = {key: {"questions": len(scores), "modal_correct": sum(a for a, _ in scores),
                              "text_correct": sum(b for _, b in scores), "wins": sum(a > b for a, b in scores),
                              "losses": sum(a < b for a, b in scores)}
                          for key, scores in sorted(ocr_sections.items())}
    text = {}
    for kind, name in variants.items():
        scores, lens, changed = [], [], []
        for part in range(4):
            path = args.groups / f"{name}-text-part{part}.try1"
            assert not rows(path / "failures.jsonl")
            score = rows(path / "per_question_scores.jsonl")
            trace = {r["doc_id"]: r["output_ids"] for r in rows(path / "token_trace.jsonl")}
            assert sorted(trace) == list(range(1250)) and len(score) == 1250
            assert [r["original_doc_id"] for r in score] == list(range(1250*part,1250*(part+1)))
            scores.extend(r["score"] for r in score)
            lens.extend(len(trace[i]) for i in range(1250))
            changed.extend(tuple(trace[i]) for i in range(1250))
        text[kind] = scores, lens, changed
    result["textvqa"] = {
        kind: {"score": 100 * sum(scores)/len(scores), "median_tokens": median(lens),
               "capped": sum(n == 128 for n in lens), "empty_token_outputs": sum(n == 0 for n in lens)}
        for kind, (scores, lens, ids) in text.items()}
    result["textvqa"]["changed_output_tokens"] = sum(a != b for a, b in zip(text["modal"][2], text["text"][2]))
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
