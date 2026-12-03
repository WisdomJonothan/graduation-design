"""Cluster the paired equal-loss OCRBench contrast by identical encoded images."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from paired_bootstrap import PAIR, interval, load


def run(project, dest):
    images, docs = [], []
    reader = pq.ParquetFile(project / "data/ocrbench-test.parquet")
    for batch in reader.iter_batches(columns=["image", "question", "question_type", "answer", "dataset"], batch_size=8):
        for row in batch.to_pylist():
            images.append(hashlib.sha256(row.pop("image")["bytes"]).hexdigest())
            docs.append(row)
    assert len(images) == 1000 and len(set(images)) == 930
    control, equal, n = PAIR["ocr"]
    a, b = (load(project / "results" / name, n) for name in (control, equal))
    categories = defaultdict(list)
    scores = []
    for original, left, right in zip(docs, a, b, strict=True):
        assert all(left["doc"][k] == right["doc"][k] == v for k, v in original.items())
        pair = [left["ocrbench_accuracy"]["score"], right["ocrbench_accuracy"]["score"]]
        categories[original["question_type"]].append(pair)
        scores.append(pair)
    def counts(group):
        pairs = np.asarray(group, dtype=float)
        d = np.diff(pairs, axis=1).ravel()
        return {"n": len(group), "default": 100 * float(pairs[:, 0].mean()),
                "equal": 100 * float(pairs[:, 1].mean()), "gain_pp": 100 * float(d.mean()),
                "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
    delta = np.diff(np.asarray(scores, dtype=float), axis=1).ravel()
    result = {"overall": counts(scores), "unique_images": len(set(images)),
              "categories": {label: counts(group) for label, group in categories.items()},
              "image_bootstrap_95ci_pp": interval(delta, images),
              "sampling": "20,000 paired resamples of SHA256 of image bytes, accuracy denominator in questions."}
    partial = dest.with_suffix(".tmp")
    partial.write_text(json.dumps(result, indent=2))
    partial.replace(dest)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
