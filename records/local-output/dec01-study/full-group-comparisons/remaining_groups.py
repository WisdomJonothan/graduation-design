"""Score the pre-registered 3,324 TextVQA questions from the full predictions."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from aggregate import load_scores, paired
from group_worker import methods, prior, project, read, root


def selected_image_data(plan):
    rows = [row for path in sorted((project / "data/textvqa-val").glob("validation-*-of-00003.parquet"))
            for row in pq.read_table(path, columns=["image_id", "question_id"]).to_pylist()]
    assert len(rows) == 5000
    indices = plan["original_doc_ids"]
    assert indices == sorted(set(indices)) and len(indices) == plan["sample_size"] == 3324
    assert [rows[i]["question_id"] for i in indices] == plan["question_ids"]
    image_ids = [rows[i]["image_id"] for i in indices]
    assert len(set(image_ids)) == plan["image_count"] == 2114
    return indices, image_ids, [r["question_id"] for r in rows]


def main(wait):
    plan_path = prior / "remaining-image-plan.json"
    plan = read(plan_path)
    ids, images, question_ids = selected_image_data(plan)
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    print(f"Registered {len(ids)} questions and {len(set(images))} images at {digest}", flush=True)
    if not wait:
        return
    tasks = [r for r in read(root / "registered.json")["tasks"] if r["task"] == "textvqa"]
    while any(not (root / (task["name"] + ".done")).is_file() for task in tasks):
        time.sleep(60)
    scores = {variant: np.full(5000, np.nan) for variant in methods}
    for task in tasks:
        output = Path(read(root / (task["name"] + ".done"))["target"])
        original = read(output / "holdout_manifest.json")["original_doc_ids"]
        assert original == read(prior / task["plan"])["original_doc_ids"]
        assert np.isnan(scores[task["method"]][original]).all()
        scores[task["method"]][original] = load_scores(task, output, question_ids)
    assert all(np.isfinite(v).all() for v in scores.values())
    selected = {name: v[ids] for name, v in scores.items()}
    result = {"questions": len(ids), "images": len(set(images)), "plan_sha256": digest,
              "scope": plan["selection"], "point_estimate_unit": "question",
              "scores": {name: 100 * float(v.mean()) for name, v in selected.items()},
              "modal_minus_shared": paired(selected["calA8-modal"] - selected["calA8-shared"], images)}
    path = root / "textvqa-remaining-images-paired.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(path)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    main(parser.parse_args().wait)
