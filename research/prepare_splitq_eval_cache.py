"""Build SplitQ's native offline Arrow snapshots from the frozen MASQuant task data."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import datasets

from splitq.evaluation.cache import SNAPSHOTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    work = args.output
    work.mkdir(parents=True, exist_ok=True)
    ocr = [args.project / "data/ocrbench-test.parquet"]
    text = sorted((args.project / "data/textvqa-val").glob("validation-*-of-00003.parquet"))
    assert len(text) == 3 and all(x.is_file() for x in ocr + text)
    result = {}
    for path, split, files, count in (
        ("echo840/OCRBench", "test", ocr, 1000),
        ("lmms-lab/textvqa", "validation", text, 5000),
    ):
        relative, prefix = SNAPSHOTS[path, "default"]
        directory = work / relative
        directory.mkdir(parents=True, exist_ok=True)
        dataset = datasets.load_dataset("parquet", data_files={split: list(map(str, files))},
                                        cache_dir=str(work / "builders"))[split]
        assert len(dataset) == dataset.info.splits[split].num_examples == count
        assert len(dataset.info.splits) == 1 and "image" in dataset.column_names
        cache = [Path(p["filename"]) for p in dataset.cache_files]
        if len(cache) == 1:
            names = [f"{prefix}-{split}.arrow"]
        else:
            names = [f"{prefix}-{split}-{n:05d}-of-{len(cache):05d}.arrow" for n in range(len(cache))]
        for src, name in zip(cache, names):
            dest = directory / name
            if not dest.exists():
                os.link(src, dest)
            else:
                assert dest.samefile(src)
        dataset.info.write_to_directory(str(directory))
        sources = {}
        for file in files:
            content = hashlib.sha256()
            with file.open("rb") as handle:
                for block in iter(lambda: handle.read(8 << 20), b""):
                    content.update(block)
            sources[str(file)] = content.hexdigest()
        result[path] = {"split": split, "n": count, "source_parquet_sha256": sources, "snapshot_files": names}
        print(path, split, len(dataset), dataset.features["image"], flush=True)
    marker = work / "snapshots-verified.json"
    temp = marker.with_suffix(".partial")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(marker)


if __name__ == "__main__":
    main()
