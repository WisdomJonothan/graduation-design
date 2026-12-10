#!/usr/bin/env python3
"""Full 2x2 (loss x calibration draw) analysis for the W4A4 project.

Run on the server:
  python analyze_2x2.py --out /homeB/wujiaheng/masquant-adraw2-full-20261206/twobytwo

Arms (work dir under /homeB/wujiaheng/):
  L0        author-loss  + draw1 : masquant-author-loss-modal-full-20261204
  Lm        normalised   + draw1 : masquant-normalized-modal-full-20261204
  Adraw2    author-loss  + draw2 : masquant-adraw2-full-20261206
  Lmdraw2   normalised   + draw2 : masquant-draw2-full-20261205

Scores are the official soft VQA accuracy stored per question (0/0.3/0.6/0.9/1).
Uncertainty: cluster bootstrap over the image key of each question (2000 resamples).
"""
import argparse, glob, json, os, random, statistics

ROOT = "/homeB/wujiaheng"
PARTS = [f"textvqa-{i}" for i in range(10)]

ARMS = {
    "L0":      "masquant-author-loss-modal-full-20261204",
    "Lm":      "masquant-normalized-modal-full-20261204",
    "Adraw2":  "masquant-adraw2-full-20261206",
    "Lmdraw2": "masquant-draw2-full-20261205",
}


def load_arm(work, parts):
    scores, images = {}, {}
    done = []
    for p in parts:
        fs = sorted(glob.glob(os.path.join(ROOT, work, "attempts", f"{p}.try*", "results", "per_question_scores.jsonl")))
        if not fs:
            continue
        f = fs[-1]
        rows = [json.loads(line) for line in open(f)]
        if not rows:
            continue
        samples = f.replace("per_question_scores.jsonl", "samples.json")
        items = None
        if os.path.exists(samples):
            d = json.load(open(samples))
            items = list(d.values())[0]
        for r in rows:
            key = f"{p}:{r['doc_id']}"
            scores[key] = float(r["score"])
            img = None
            if items is not None and r["doc_id"] < len(items):
                doc = items[r["doc_id"]].get("doc", {})
                img = doc.get("image") or doc.get("flickr_original_url") or doc.get("question_id")
            images[key] = str(img)
        done.append(p)
    return scores, images, done


def mean(xs):
    return 100.0 * sum(xs) / len(xs) if xs else float("nan")


def paired(a, ia, b, ib, seed=20261207, resamples=2000):
    keys = [k for k in a if k in b]
    if not keys:
        return None
    diffs = {k: a[k] - b[k] for k in keys}
    clusters = {}
    for k in keys:
        clusters.setdefault(ia[k], []).append(diffs[k])
    cl = list(clusters)
    rnd = random.Random(seed)
    boots = []
    for _ in range(resamples):
        acc = []
        for _ in range(len(cl)):
            acc.extend(clusters[rnd.choice(cl)])
        boots.append(100.0 * sum(acc) / len(acc))
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
    return dict(n=len(keys), clusters=len(cl),
                a=mean([a[k] for k in keys]), b=mean([b[k] for k in keys]),
                delta=100.0 * sum(diffs.values()) / len(keys), ci95=[lo, hi])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default=",".join(PARTS))
    args = ap.parse_args()
    parts = [p for p in args.parts.split(",") if p]

    data = {}
    for name, work in ARMS.items():
        s, i, done = load_arm(work, parts)
        data[name] = (s, i)
        print(f"{name:8s} parts={len(done):2d} questions={len(s)} mean={mean(list(s.values())):.3f}")

    report = {}
    for tag, (x, y) in {
        "Lm_minus_L0": ("Lm", "L0"),
        "draw2_minus_draw1_at_author": ("Adraw2", "L0"),
        "draw2_minus_draw1_at_normalized": ("Lmdraw2", "Lm"),
        "loss_at_draw2": ("Lmdraw2", "Adraw2"),
        "loss_at_draw1": ("Lm", "L0"),
        "draw_and_loss_vs_baseline": ("Lmdraw2", "L0"),
    }.items():
        a, ia = data[x]
        b, ib = data[y]
        r = paired(a, ia, b, ib)
        if r:
            report[tag] = r
            print(f"{tag:36s} n={r['n']:5d} {x}={r['a']:.2f} {y}={r['b']:.2f} "
                  f"delta={r['delta']:+.3f} CI95=[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "twobytwo.json"), "w") as f:
        json.dump({"arms": {k: mean(list(v[0].values())) for k, v in data.items()},
                   "n": {k: len(v[0]) for k, v in data.items()},
                   "paired": report}, f, indent=2)

    rows = ["| 对比 | n | 左臂 | 右臂 | Δ (pp) | 95% CI |", "|---|---|---|---|---|---|"]
    label = {"loss_at_draw1": "损失效应 @draw1", "loss_at_draw2": "损失效应 @draw2",
             "draw2_minus_draw1_at_author": "抽样效应 @作者损失", "draw2_minus_draw1_at_normalized": "抽样效应 @归一化",
             "draw2_and_loss_vs_baseline": "本文(draw2) vs 基线(draw1 author)", "Lm_minus_L0": "本文(draw1) vs 基线"}
    for tag, r in report.items():
        rows.append(f"| {label.get(tag, tag)} | {r['n']} | {r['a']:.2f} | {r['b']:.2f} | "
                    f"{r['delta']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
    md = "\n".join(rows) + "\n"
    with open(os.path.join(args.out, "twobytwo.md"), "w") as f:
        f.write(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
