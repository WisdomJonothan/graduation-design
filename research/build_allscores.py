import json, glob, os, sys

work = sys.argv[1]
out = os.path.join(work, "textvqa-all-scores.jsonl")
rows = []
for part in [f"textvqa-{i}" for i in range(10)]:
    hits = sorted(glob.glob(f"{work}/attempts/{part}.try*/results/samples.json"))
    if not hits:
        print("missing", part); continue
    h = hits[-1]
    base = os.path.dirname(h)
    samples = json.load(open(h))["textvqa_val"]
    scores = {}
    for line in open(os.path.join(base, "per_question_scores.jsonl")):
        r = json.loads(line)
        scores[r["doc_id"]] = r
    preds = {}
    for line in open(os.path.join(base, "predictions.jsonl")):
        r = json.loads(line)
        preds[r["doc_id"]] = r.get("prediction")
    for s in samples:
        did = s["doc_id"]
        sc = scores.get(did)
        if sc is None:
            continue
        rows.append({
            "original_doc_id": sc["original_doc_id"],
            "score": sc["score"],
            "prediction": preds.get(did),
            "part": part,
            "question_id": s["doc"]["question_id"],
            "image_id": s["doc"].get("flickr_original_url"),
        })
rows.sort(key=lambda r: r["original_doc_id"])
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(out, len(rows), "first", rows[0]["original_doc_id"], "last", rows[-1]["original_doc_id"])
