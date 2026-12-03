"""Measure full-answer agreement alongside the released OCRBench recognition score."""
from pathlib import Path
import argparse
import json
import numpy as np


def normalized(value):
    return value.lower().strip().replace("\n", " ")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("strict", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    paths = {"BF16": args.results / "author-bf16-continuation-full",
             "W4A8": args.results / "author-w4a8-continuation-full",
             "W4A8_equal": args.results / "author-w4a8-eq1-20261201-full",
             "W4A4_original": args.results / "author-w4a4-cmc-full",
             "W4A4_bound_rotate": args.strict / "strict-ocr1000"}
    report = {"scope": "Six printed/handwritten recognition categories of OCRBench. Full-string agreement is a descriptive secondary measure using the task's case/whitespace normalization.",
              "methods":{}}
    reference = None
    for method, path in paths.items():
        samples = json.loads((path / "samples.json").read_text())["ocrbench"]
        selected = sorted([r for r in samples if r["doc"]["question_type"] in {
            "Regular Text Recognition", "Irregular Text Recognition", "Artistic Text Recognition",
            "Handwriting Recognition", "Digit String Recognition", "Non-Semantic Text Recognition"}],
            key=lambda r:r["doc_id"])
        docs = [(r["doc_id"], r["doc"]) for r in selected]
        if reference is None:
            reference = docs
        assert docs == reference and len(docs) == 300
        subset, exact, extra, words = [], [], [], []
        for r in selected:
            pred = normalized(r["filtered_resps"][0])
            answers = r["doc"]["answer"]
            if isinstance(answers, str):
                answers = [answers]
            gold = [normalized(ans) for ans in answers]
            assert all(gold)
            found = any(a in pred for a in gold)
            assert found == bool(r["ocrbench_accuracy"]["score"])
            subset.append(found)
            exact.append(pred in gold)
            extra.append(found and pred not in gold)
            words.append(len(pred.split()))
        report["methods"][method] = {"n":len(docs), "official_positive":sum(subset),
            "full_string_match":sum(exact), "official_positive_with_extra_characters":sum(extra),
            "mean_words":float(np.mean(words))}
    args.output.write_text(json.dumps(report,indent=2) + "\n")


if __name__ == "__main__":
    main()
