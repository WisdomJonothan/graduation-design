"""Score the frozen 7B candidate with per-image pairing and report the matched 3B gain."""
from pathlib import Path
import json
import time
import hashlib
import numpy as np


work = Path(__file__).resolve().parent
three = Path("/homeB/wujiaheng/masquant-replication128-20261201")
plan = json.loads((three / "plan.json").read_text())
expected = list(zip(plan["original_doc_ids"], plan["question_ids"]))
assert len(expected) == len(set(plan["image_ids"])) == 128


def load_scores(base):
    rows = [json.loads(line) for line in (base / "per_question_scores.jsonl").read_text().splitlines()]
    assert [(r["original_doc_id"], r["question_id"]) for r in rows] == expected
    values = np.array([r["score"] for r in rows], dtype=float)
    official = json.loads((base / "summary.json").read_text())["results"]["textvqa_val"]["exact_match,none"]
    assert np.isclose(values.mean(), official)
    return values


if __name__ == "__main__":
    dirs = {"7b_bf16": work / "bf16-textvqa128", "7b_native": work / "native-textvqa128",
            "7b_candidate": work / "bound7-textvqa128", "3b_native": three / "native",
            "3b_candidate": three / "rotate-calA4-bound7"}
    while not all((p / "summary.json").is_file() for p in dirs.values()):
        time.sleep(45)
    scores = {label: load_scores(p) for label, p in dirs.items()}
    diff7 = scores["7b_candidate"] - scores["7b_native"]
    diff3 = scores["3b_candidate"] - scores["3b_native"]
    indexes = np.random.default_rng(20261202).integers(0, len(expected), (20000, len(expected)))
    report = {"n": len(expected), "scores": {k: round(100 * v.mean(), 5) for k, v in scores.items()},
              "plan_sha256": hashlib.sha256((three / "plan.json").read_bytes()).hexdigest(),
              "contrasts": {}}
    for name, difference in [("7b_gain", diff7), ("3b_gain", diff3),
                             ("7b_gain_minus_3b_gain", diff7 - diff3)]:
        report["contrasts"][name] = {"gain_pp": 100 * difference.mean(),
              "paired_image_bootstrap_ci95_pp": np.quantile(100 * difference[indexes].mean(axis=1), [.025, .975]).tolist(),
              "wins": int((difference > 0).sum()), "losses": int((difference < 0).sum())}
    tmp = work / "paired-report.tmp"
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(work / "paired-report.json")
