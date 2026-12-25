"""Break down where guard swaps happen and how they relate to score changes.
Run on server: python analyze2.py <run-dir> [--work <input-dir>] [--first <rank-dir>]
"""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

EOS = 151645


def rows(p):
    return [json.loads(x) for x in (Path(p) / "per_question_scores.jsonl").read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--work", default=None)
    ap.add_argument("--first", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    work = Path(a.work) if a.work else run.parent / "input-0"
    base = rows(work / "out")
    new = rows(run)
    dec = json.loads((run / "decisions.json").read_text())
    out = {"n": len(new), "base": 100 * sum(x["score"] for x in base) / len(base), "new": 100 * sum(x["score"] for x in new) / len(new)}
    by_doc = defaultdict(list)
    for d in dec:
        by_doc[d["doc_id"]].append(d)
    # questions with at least one swap: outcome
    groups = {"onset": [], "later": [], "both": []}
    for i in range(len(new)):
        sw = [d for d in by_doc[i] if d["swap"]]
        if not sw:
            continue
        onset = any(d["step"] == 0 for d in sw)
        later = any(d["step"] > 0 for d in sw)
        key = "both" if (onset and later) else ("onset" if onset else "later")
        groups[key].append(new[i]["score"] - base[i]["score"])
    out["swap_question_outcome"] = {k: {"n_q": len(v), "net_score": sum(v), "up": sum(x > 0 for x in v), "down": sum(x < 0 for x in v)} for k, v in groups.items()}
    # fixed vs lost counts at question level for each group
    sw = [d for d in dec if d["swap"]]
    out["swaps_total"] = len(sw)
    out["swap_steps"] = dict(Counter(d["step"] for d in sw).most_common(10))
    out["swap_eos_in_top2"] = sum(1 for d in sw if EOS in d["ids"])
    out["swap_eos_top1"] = sum(1 for d in sw if d["ids"][0] == EOS)
    out["swap_eos_top2"] = sum(1 for d in sw if d["ids"][1] == EOS)
    # margin distribution of swaps
    ms = sorted(d["margin"] for d in sw)
    if ms:
        out["margin_swapped_quantiles"] = [round(ms[int(q * (len(ms) - 1))], 3) for q in (0, 0.25, 0.5, 0.75, 1)]
    # score changes by question overall
    out["q_changed_score"] = sum(1 for i in range(len(new)) if new[i]["score"] != base[i]["score"])
    out["q_up"] = sum(1 for i in range(len(new)) if new[i]["score"] > base[i]["score"])
    out["q_down"] = sum(1 for i in range(len(new)) if new[i]["score"] < base[i]["score"])
    if a.first:
        fr = rows(a.first)
        out["first"] = 100 * sum(x["score"] for x in fr) / len(fr)
        fsw = [i for i in range(len(new)) if fr[i]["score"] != new[i]["score"]]
        out["qs_diff_first_vs_new"] = len(fsw)
        out["first_up_new_down"] = sum(1 for i in fsw if new[i]["score"] < fr[i]["score"])
        out["first_down_new_up"] = sum(1 for i in fsw if new[i]["score"] > fr[i]["score"])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
