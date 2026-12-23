"""Audit the first shared-prefix disagreement, not overall QA accuracy.

Run here with python3 verify_prefix_replay.py. If retries live elsewhere, pass
--prefix DIR to prefer complete per-arm outputs there over prefix22.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
EOS = {151643, 151645}
CASES = ("small", "real")


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(p, key):
    seq = [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines()]
    out = {key(r): r for r in seq}
    if len(seq) != len(out):
        raise ValueError(f"Duplicate keys in {p}")
    return out


def checked(condition, msg):
    if not condition:
        raise ValueError(msg)


def read_arm(folder, arm, ref, quant, forced):
    done = load(folder / "done.json")
    filename, col = ("positions.jsonl", "side") if forced else ("trace.jsonl", "k")
    dd = rows(folder / filename, lambda r: (r["case"], r["id"], r[col]))
    checked((done["arm"], done["n"]) == (arm, len(dd)), str(folder))
    if forced:
        checked(done["ref"] == ref and len(dd) == 288, str(folder))
        checked(Counter(k[0] for k in dd) == dict(pilot32=32, real=128, small=128), str(folder))
    else:
        checked((done["reference"], done["quant"]) == (ref, quant), str(folder))
        checked(done["identical"] == sum(r["matches"] for r in dd.values()), str(folder))
    return dd


def inspect_step(trace, forced, i):
    old = trace["ids"][i]
    row = forced["steps"][i]
    pick = row["picked"]
    gaps = dict(zip(trace["top"][i], trace["gaps"][i]))
    checked(len(gaps) == 32 and max(gaps.values()) == 0, "Invalid top-32 scores")
    tied = [t for t, gap in gaps.items() if gap == 0]
    stop_tie = row["stop_gap"] == 0
    # Only ties involving the teacher token or the stop vs word choice
    # can be read from prefix22. Unrelated rival scores are not stored.
    word_tie = row["stop_gap"] < 0 and row["word_gap"] == 0
    return dict(
        replay=old, picked=pick, exact=pick == old,
        same_stop_decision=(old in EOS) == (pick in EOS),
        replay_top_tie=len(tied) > 1,
        replay_stop_word_tie=any(t in EOS for t in tied) and any(t not in EOS for t in tied),
        replay_tied_ids=tied if len(tied) > 1 else [],
        picked_gap_in_replay_top32=gaps.get(pick),
        prefix_stop_word_tie=stop_tie, prefix_visible_word_tie=word_tie,
        prefix_stop_gap=row["stop_gap"], prefix_teacher_word_gap=row["word_gap"],
    )


def compare(key, a, b, x, y):
    case, item, side = key
    info = dict(id=item, side=side, before=a["before"], after=a["after"],
                outcome={(True, False): "lost", (True, True): "kept",
                         (False, False): "both_wrong", (False, True): "gained"}
                        [a["ref_correct"], a["quant_correct"]])
    checked(all(a[k] == b[k] for k in ("before", "after", "ref_correct", "quant_correct")), key)
    checked(all(x[k] == y[k] for k in ("digest", "ids", "text", "ref")), key)
    checked(len(x["steps"]) == len(y["steps"]) == len(x["ids"]), key)
    if not a["matches"] or not b["matches"]:
        return dict(info, skipped="replay_not_reproduced")
    if not a["raw_greedy"] or not b["raw_greedy"]:
        return dict(info, skipped="replay_not_greedy")
    if x["ids"] != a["ids"] or x["text"] != a["generated"]:
        return dict(info, skipped="teacher_trajectory_changed")
    i = next((j for j, (s, t) in enumerate(zip(a["ids"], b["ids"])) if s != t), None)
    if i is None:
        return dict(info, skipped="no_comparable_disagreement")
    checked(x["ids"][:i] == b["ids"][:i], key)
    left = inspect_step(a, x, i)
    right = inspect_step(b, y, i)
    kind = ("continued_after_bf_stop" if left["replay"] in EOS else
            "stopped_before_bf" if right["replay"] in EOS else
            "first_token" if i == 0 else "later_token")
    return dict(info, index0=i, kind=kind, bf=left, quant=right,
                both_exact=left["exact"] and right["exact"],
                forced_picks_equal=left["picked"] == right["picked"])


def counts(rows):
    result = dict(n=len(rows), both_exact=sum(r["both_exact"] for r in rows),
                  forced_picks_equal=sum(r["forced_picks_equal"] for r in rows))
    for arm in ("bf", "quant"):
        values = [r[arm] for r in rows]
        errors = [r for r in values if not r["exact"]]
        result[arm] = dict(
            exact=len(values)-len(errors), mismatch=len(errors),
            stop_decision_changed=sum(not r["same_stop_decision"] for r in errors),
            replay_top_ties=sum(r["replay_top_tie"] for r in values),
            replay_stop_word_ties=sum(r["replay_stop_word_tie"] for r in values),
            prefix_stop_word_ties=sum(r["prefix_stop_word_tie"] for r in values),
            prefix_visible_word_ties=sum(r["prefix_visible_word_tie"] for r in values),
            mismatches_with_replay_top_tie=sum(r["replay_top_tie"] for r in errors),
            mismatches_picked_also_at_replay_max=sum(r["picked_gap_in_replay_top32"] == 0 for r in errors),
        )
    return result


def audit(prefix_roots, ref, arm):
    folders = {}
    missing = []
    for name in (ref, arm):
        for forced in (False, True):
            roots = prefix_roots if forced else [BASE / "diverge22"]
            filename = "positions.jsonl" if forced else "trace.jsonl"
            p = next((root/name for root in roots if (root/name/"done.json").is_file()
                      and (root/name/filename).is_file()), None)
            if p is None:
                missing.append(f"{name}/{filename}")
            folders[name, forced] = p
    if missing:
        return {"missing": missing}
    a, b, x, y = [read_arm(folders[name, forced], name, ref, arm, forced)
                  for forced in (False, True) for name in (ref, arm)]
    checked(a.keys() == b.keys() and x.keys() == y.keys() and a.keys() <= x.keys(), arm)
    out = {"sources": {name: folders[name, True].parent.name for name in (ref, arm)}}
    for case in CASES:
        base = BASE / (case + "_runs")
        originals = [rows(base/k/"rows.jsonl", lambda r: r["id"]) for k in (ref, arm)]
        f, q = originals
        checked(len(f) == 64 and f.keys() == q.keys(), case)
        expected = {(case, i, k) for i in f for k in "ab" if f[i]["pred_"+k] != q[i]["pred_"+k]}
        checked(expected == {k for k in a if k[0] == case}, (arm, case))
        details = []
        for key in sorted(expected):
            _, item, side = key
            checked(f[item]["inputs"][side] == q[item]["inputs"][side] == x[key]["digest"], key)
            checked((a[key]["before"], a[key]["after"]) == (f[item]["pred_"+side], q[item]["pred_"+side]), key)
            checked((a[key]["ref_correct"], a[key]["quant_correct"]) == (f[item]["ok_"+side], q[item]["ok_"+side]), key)
            details.append(compare(key, a[key], b[key], x[key], y[key]))
        valid = [r for r in details if "skipped" not in r]
        result = dict(changed_text=len(details), skipped=Counter(r["skipped"] for r in details if "skipped" in r),
                      all=counts(valid), details=details)
        for col in ("kind", "outcome"):
            result["by_"+col] = {v: counts([r for r in valid if r[col] == v]) for v in sorted({r[col] for r in valid})}
        out[case] = result
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", type=Path, action="append", default=[])
    roots = [BASE / p for p in ap.parse_args().prefix] + [BASE / "prefix22"]
    result = dict(scope="Changed free-generated texts only. Exact tokens at the first disagreement, with identical previous tokens. Outcomes use the diagnostic strict comparison.",
                  ties="Replay ties use equal maxima among logged top 32. Fixed-prefix data identify stop vs word ties and ties involving the teacher word only.",
                  results={}, skipped={})
    for ref, arm in (("bf", "mas"), ("bf", "mas2"), ("splitbf", "split")):
        data = audit(roots, ref, arm)
        if "missing" in data:
            result["skipped"][arm] = data["missing"]
            print(arm, "skipped", data["missing"])
            continue
        result["results"][arm] = data
        for case in CASES:
            s = data[case]["all"]
            print(arm, case, "n", s["n"], "both exact", s["both_exact"],
                  "bf mismatches", s["bf"]["mismatch"], "quant mismatches", s["quant"]["mismatch"])
    (BASE / "verify_prefix_replay.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()

