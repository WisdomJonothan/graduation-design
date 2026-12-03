"""Freeze a page-disjoint DocVQA validation sample and screen OCRBench overlap."""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageOps
import pyarrow as pa
import pyarrow.parquet as pq


def image_signature(raw):
    digest = hashlib.sha256(raw).hexdigest()
    with Image.open(BytesIO(raw)) as opened:
        image = ImageOps.exif_transpose(opened)
        shot = image.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
        pixels = list(shot.getdata())
        fingerprint = 0
        for y in range(16):
            for x in range(16):
                index = y * 17 + x
                fingerprint = (fingerprint << 1) | (pixels[index] > pixels[index + 1])
        return digest, image.width / image.height, fingerprint


def verified_sources(root, source):
    for item in source["files"]:
        shard = root / Path(item["rfilename"]).name
        if shard.stat().st_size != item["size"]:
            raise ValueError(f"Unexpected size of {shard}")
        with shard.open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024**2), b""):
                h.update(block)
        if h.hexdigest() != item["lfs"]["sha256"]:
            raise ValueError(f"Unexpected contents of {shard}")
        yield shard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ocrbench", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-plan", type=Path, help="Exclude all source documents in an earlier sample")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads((args.source / "source-revision.json").read_text(encoding="utf-8"))
    excluded = json.loads(args.exclude_plan.read_text(encoding="utf-8")) if args.exclude_plan else {}
    excluded_documents = set(excluded.get("source_documents", []))
    shards = list(verified_sources(args.source, source))
    ocr_signatures = set()
    reader = pq.ParquetFile(args.ocrbench)
    for batch in reader.iter_batches(batch_size=8, columns=["image"]):
        ocr_signatures.update(image_signature(row["image"]["bytes"]) for row in batch.to_pylist())
    exact_ocr = {sig[0] for sig in ocr_signatures}

    signatures, questions = {}, defaultdict(list)
    total = 0
    for si, shard in enumerate(shards):
        reader = pq.ParquetFile(shard)
        for gi in range(reader.num_row_groups):
            batch = reader.read_row_group(gi, columns=["docId", "questionId", "ucsf_document_id", "answers", "image"])
            for i, row in enumerate(batch.to_pylist()):
                total += 1
                key = row["docId"]
                if key not in signatures:
                    signatures[key] = image_signature(row["image"]["bytes"])
                if row["ucsf_document_id"] not in excluded_documents and any(a.strip() for a in row["answers"]):
                    questions[key].append((si, gi, i, row["questionId"], row["ucsf_document_id"], key))
    eligible = []
    distinct_pages = set()
    for key in sorted(signatures):
        digest, aspect, fingerprint = signatures[key]
        similar = any(abs(aspect / ratio - 1) <= .03 and bin(fingerprint ^ other).count("1") <= 8
                      for _, ratio, other in ocr_signatures)
        if key in questions and digest not in exact_ocr and digest not in distinct_pages and not similar:
            eligible.append(key)
            distinct_pages.add(digest)
    rng = random.Random(args.seed)
    sample = rng.sample(sorted(eligible), 256)
    selection = sorted(rng.choice(questions[key]) for key in sample)
    grouped = defaultdict(list)
    for si, gi, i, *_ in selection:
        grouped[si, gi].append(i)
    selected = []
    for (si, gi), indices in grouped.items():
        table = pq.ParquetFile(shards[si]).read_row_group(gi)
        selected.append(table.take(pa.array(indices, type=pa.int64())))
    table = pa.concat_tables(selected)
    ids = [qid for _, _, _, qid, *_ in selection]
    assert len(ids) == len(set(ids)) == table.num_rows == 256
    assert table["questionId"].to_pylist() == ids
    assert all(row["data_split"] == "val" for row in table.select(["data_split"]).to_pylist())
    hashes = [hashlib.sha256(row["image"]["bytes"]).hexdigest()
              for row in table.select(["image"]).to_pylist()]
    assert len(set(hashes)) == 256
    manifest = {"dataset": source["dataset"], "revision": source["revision"], "seed": args.seed,
                "scope": "One question per sampled page. Paired intervals cluster by original UCSF document.",
                "available_questions": total, "available_pages": len(signatures), "eligible_pages": len(eligible),
                "ocrbench_comparison_image_hashes": len(exact_ocr),
                "overlap_filter": "Raw SHA-256 or a 256-bit image difference hash distance <=8 with aspect ratio within 3%",
                "question_ids": ids, "page_ids": [row[-1] for row in selection],
                "source_documents": [document for _, _, _, _, document, _ in selection],
                "source_locations": [row[:3] for row in selection], "image_sha256": hashes}
    manifest["excluded_source_documents"] = sorted(excluded_documents)
    assert not excluded_documents.intersection(manifest["source_documents"])
    args.output.mkdir(parents=True, exist_ok=False)
    pq.write_table(table, args.output / "page-sample.parquet")
    (args.output / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(ids)} questions, {len(set(manifest['source_documents']))} source documents, {len(eligible)} eligible pages")


if __name__ == "__main__":
    main()
