"""Fetch the registered COCO images through the workstation's public network."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import requests
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    plan = json.loads((args.directory / "selection.json").read_text())
    names = plan["image_paths"]
    assert len(set(names)) == len(names) == 256

    def fetch(name):
        rel = Path(name)
        assert rel.parts[:2] == ("coco", "train2017") and len(rel.parts) == 3
        assert len(rel.stem) == 12 and rel.stem.isdecimal() and rel.suffix == ".jpg"
        path = args.directory / "images" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temp = path.with_suffix(".partial")
            url = "https://s3.amazonaws.com/images.cocodataset.org/train2017/" + rel.name
            for attempt in range(4):
                try:
                    r = requests.get(url, timeout=(12, 35))
                    r.raise_for_status()
                    temp.write_bytes(r.content)
                    with Image.open(temp) as img:
                        assert img.format == "JPEG"
                        img.load()
                    temp.replace(path)
                    break
                except (requests.RequestException, OSError):
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        with Image.open(path) as img:
            img.load()
            assert img.format == "JPEG"
            size = img.size
        return {"name":name, "size":size, "bytes":path.stat().st_size,
                "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(fetch, names))
    (args.directory / "local-verified.json").write_text(json.dumps(rows, indent=2))
    print(len(rows), sum(r["bytes"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
