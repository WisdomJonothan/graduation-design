"""List all TextVQA items left after the registered W4A4 diagnostic images."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("development32", type=Path)
    parser.add_argument("confirmation128", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = load(args.samples)["textvqa_val"]
    assert [r["doc_id"] for r in table] == list(range(5000))
    images = [r["doc"]["flickr_original_url"] for r in table]
    development = set(range(1200))
    development.update(random.Random(20261130).sample(range(1200, 5000), 128))
    development.update(load(args.development32)["original_doc_ids"])
    excluded = {images[i] for i in development}
    replication = load(args.confirmation128)
    rep_images = set(replication["image_ids"])
    assert len(excluded) == replication["excluded_development_images"]
    assert rep_images.isdisjoint(excluded) and len(rep_images) == 128
    holdout = [i for i, image in enumerate(images) if image not in excluded | rep_images]
    kept_images = {images[i] for i in holdout}
    assert len(kept_images) + len(excluded) + len(rep_images) == len(set(images))
    payload = {"exclusions": {"development_images": len(excluded), "confirmation_images": len(rep_images)},
               "sample_size": len(holdout), "image_count": len(kept_images),
               "selection": "All questions on images outside the registered W4A4 diagnostic and confirmation sets. These images were present in earlier full A6/A8 reports.",
               "development32_sha256": hashlib.sha256(args.development32.read_bytes()).hexdigest(),
               "confirmation128_sha256": hashlib.sha256(args.confirmation128.read_bytes()).hexdigest(),
               "original_doc_ids": holdout, "question_ids": [table[i]["doc"]["question_id"] for i in holdout]}
    encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    if args.output.exists():
        if args.output.read_bytes() != encoded:
            raise FileExistsError("A different image subset is already frozen at this path")
    else:
        with args.output.open("xb") as handle:
            handle.write(encoded)
    print(len(holdout), len(kept_images), hashlib.sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
