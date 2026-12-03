"""Compare two routes to shorter decoded answers on matching TextVQA questions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np


def items(path):
    obj = json.loads((path / "samples.json").read_text())["textvqa_val"]
    return {r["doc"]["question_id"]: r for r in obj}


def words(item):
    return item["filtered_resps"][0].lower().split()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root = args.results
    default = items(root / "author-textvqa-w4a8-full")
    equal = items(root / "author-textvqa-eq1-w4a8-full")
    eos = {}
    for part in range(2):
        half = items(root / f"full-a8-eos-2-part{part}-20261130")
        assert len(half) == 2500 and half.keys().isdisjoint(eos)
        eos.update(half)
    assert len(default) == 5000 and default.keys() == equal.keys() == eos.keys()
    gain_combinations, firstword = Counter(), defaultdict(list)
    differences, per_image = [], defaultdict(list)
    for key, a in default.items():
        b, c = equal[key], eos[key]
        assert a["doc"] == b["doc"] == c["doc"]
        sa, sb, sc = (r["exact_match"] for r in (a, b, c))
        delta_b, delta_c = sb - sa, sc - sa
        gain_combinations[f"equal_{int(np.sign(delta_b))}__eos_{int(np.sign(delta_c))}"] += 1
        agreement = "same_first_written_word" if words(a)[:1] == words(b)[:1] else "changed_first_written_word"
        firstword[agreement].append(delta_b)
        differences.append(sb - sc)
        per_image[a["doc"]["flickr_original_url"]].append(sb - sc)
    totals = np.array([sum(v) for v in per_image.values()])
    sizes = np.array([len(v) for v in per_image.values()])
    rng = np.random.default_rng(20261202)
    bootstrap = []
    for _ in range(100):
        draw = rng.integers(0, len(totals), (200, len(totals)))
        bootstrap.extend(100 * totals[draw].sum(axis=1) / sizes[draw].sum(axis=1))
    report = {"n": len(default), "distinct_images": len(per_image),
              "scores": {n:100*np.mean([r["exact_match"] for r in obj.values()]) for n,obj in
                         [("default", default), ("equal",equal), ("default_eos2",eos)]},
              "paired_equal_minus_default_eos2_pp": 100*np.mean(differences),
              "paired_image_bootstrap_95ci_pp": np.quantile(bootstrap, [.025, .975]).tolist(),
              "direction_table_against_default": gain_combinations,
              "equal_vs_default_first_word": {k:{"n":len(v), "net_contribution_pp":100*sum(v)/5000} for k,v in firstword.items()},
              "interpretation": "First whitespace-delimited written word after lowercasing. The two strata describe the observed predictions, not an intervention on answer length."}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
