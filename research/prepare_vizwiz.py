"""Freeze a reproducible VizWiz validation subset from official release archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import subprocess
import tarfile
import zipfile
import zlib


IMAGES = "https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip"
ANNOTATIONS = "https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip"
ZIP_SIZE = 3488913457
ETAG = '"cff49831-59b08b3044b40"'
COUNT = 512
SEED = 20261202


def http_range(start, end):
    count = end - start
    if count <= 0:
        return b""
    args = ["curl.exe", "--fail", "--silent", "--show-error", "--max-time", "50",
            "--max-filesize", str(count), "--range", f"{start}-{end-1}",
            "--header", f"If-Match: {ETAG}", "--write-out", "%{http_code}", IMAGES]
    for _ in range(3):
        run = subprocess.run(args, capture_output=True, timeout=55)
        payload, status = run.stdout[:-3], run.stdout[-3:]
        if run.returncode == 0 and status == b"206" and len(payload) == count:
            return payload
    raise RuntimeError(f"Invalid response for archive range {start}:{end}: {status} {len(payload)}")


class ZipIndex(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.page_start = 0
        self.page = b""

    def seek(self, offset, origin=0):
        self.position = (0 if origin == 0 else self.position if origin == 1 else ZIP_SIZE) + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        start = self.position
        end = ZIP_SIZE if size < 0 else min(ZIP_SIZE, start + size)
        if not self.page_start <= start <= end <= self.page_start + len(self.page):
            self.page_start = min(start, ZIP_SIZE - (1 << 20))
            self.page = http_range(self.page_start, min(ZIP_SIZE, max(end, self.page_start + (1 << 20))))
        self.position = end
        return self.page[start-self.page_start:end-self.page_start]


def read_member(info, end):
    data = http_range(info.header_offset, end)
    fields = struct.unpack_from("<IHHHHHIIIHH", data)
    if fields[0] != 0x04034B50 or fields[2] & 1:
        raise ValueError(f"Invalid member: {info.filename}")
    start = 30 + fields[-2] + fields[-1]
    payload = data[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Unsupported compression for {info.filename}")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"Corrupt image {info.filename}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    root = args.data.resolve()
    out = root / "val512"
    out.mkdir(exist_ok=True)
    annotations = root / "Annotations.zip"
    with zipfile.ZipFile(annotations) as source:
        path, = [n for n in source.namelist() if Path(n).name == "val.json"]
        rows = json.loads(source.read(path))
    rows = sorted(rows, key=lambda row: row["image"])
    if len(rows) != 4319 or len({r["image"] for r in rows}) != 4319:
        raise ValueError("Unexpected official validation split")
    indices = sorted(random.Random(SEED).sample(range(len(rows)), COUNT))
    selected = [rows[i] for i in indices]
    with zipfile.ZipFile(root / "val.zip" if (root / "val.zip").exists() else ZipIndex()) as images:
        by_name = {Path(item.filename).name: item for item in images.infolist()}
        starts = sorted({item.header_offset for item in images.infolist()} | {images.start_dir})
        ends = dict(zip(starts, starts[1:]))
        paths = [by_name[r["image"]] for r in selected]
        if len(set(path.filename for path in paths)) != COUNT:
            raise ValueError("Duplicate image mapping")

        def open_image(item):
            if (root / "val.zip").exists():
                with zipfile.ZipFile(root / "val.zip") as archive:
                    return archive.read(item.filename)
            return read_member(item, ends[item.header_offset])

        chunks = []
        for part in range(8):
            dest = out / f"images-{part}.tar"
            chosen = paths[part * 64:(part + 1) * 64]
            if not dest.exists():
                temp = dest.with_suffix(".tar.partial")
                with tarfile.open(temp, mode="w") as tar, ThreadPoolExecutor(max_workers=10) as pool:
                    for item, data in zip(chosen, pool.map(open_image, chosen)):
                        member = tarfile.TarInfo("images/" + Path(item.filename).name)
                        member.size = len(data)
                        tar.addfile(member, io.BytesIO(data))
                temp.replace(dest)
            checksum = hashlib.sha256(dest.read_bytes()).hexdigest()
            chunks.append({"file": dest.name, "sha256": checksum, "images": len(chosen)})
            print(f"part {part + 1}/8 {dest.stat().st_size} bytes", flush=True)
    manifest = {"dataset": "VizWiz-VQA official validation", "images_url": IMAGES, "etag": ETAG,
                "annotations_url": ANNOTATIONS, "annotations_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
                "seed": SEED, "n": COUNT, "answerable": sum(r["answerable"] for r in selected),
                "archive_order": "sort names, then sample without replacement", "selection_ids": indices,
                "parts": chunks, "items": selected}
    final = out / "manifest.json"
    temp = final.with_suffix(".partial")
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(final)
    print("Frozen VizWiz subset complete", flush=True)


if __name__ == "__main__":
    main()

