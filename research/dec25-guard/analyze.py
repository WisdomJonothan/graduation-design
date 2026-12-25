"""Compare a guard run against the W4A4 baseline (and optionally the first-token-only rule)."""
import argparse
import json
import statistics as st
from collections import Counter
from pathlib import Path


def rows(p):
    return [json.loads(x) for x in (Path(p) / "per_question_scores.jsonl").read_text().splitlines()]


def preds(p):
    out = {}
    for x in (Path(p) / "predictions.jsonl").read_text().splitlines():
        r = json.loads(x)
        out[r["doc_id"]] = r.get("prediction")
    return out


def acc(r):
    return 100 * sum(x["score"] for x in r) / len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--work", default=None)
    ap.add_argument("--first", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    work = Path(a.work) if a.work else run.parent.parent / "input-0"
    base = rows(work / "out")
    new = rows(run)
    assert [r["original_doc_id"] for r in base] == [r["original_doc_id"] for r in new]
    out = {
        "n": len(new),
        "base": round(acc(base), 3),
        "new": round(acc(new), 3),
        "delta": round(acc(new) - acc(base), 3),
        "chg_up": sum(y["score"] > x["score"] for x, y in zip(base, new)),
        "chg_down": sum(y["score"] < x["score"] for x, y in zip(base, new)),
    }
    dec = json.loads((run / "decisions.json").read_text())
    sw = [d for d in dec if d["swap"]]
    out.update(
        decisions=len(dec),
        swaps=len(sw),
        swap_rate=round(len(sw) / max(1, len(dec)), 4),
        swap_step_top=Counter(d["step"] for d in sw).most_common(8),
        questions_with_swap=len({d["doc_id"] for d in sw}),
        onset_swaps=sum(1 for d in sw if d["step"] == 0),
    )
    bp, np_ = preds(work / "out"), preds(run)
    out["pred_changed"] = sum(bp.get(i) != np_.get(i) for i in bp)
    if sw:
        out["margin_swapped_mean"] = round(st.mean(d["margin"] for d in sw), 3)
    if a.first:
        fr = rows(a.first)
        out["first_only"] = round(acc(fr), 3)
        out["first_vs_new"] = round(acc(new) - acc(fr), 3)
        fp = preds(a.first)
        out["pred_diff_first_vs_new"] = sum(fp.get(i) != np_.get(i) for i in fp)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
