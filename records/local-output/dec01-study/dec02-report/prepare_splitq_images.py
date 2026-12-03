"""Materialize a fixed SplitQ calibration draw from the local ShareGPT4V COCO corpus."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen
import numpy as np
from PIL import Image


project = Path.home() / "masquant-repro"
stage = Path(__file__).resolve().parent
corpus, = (project / "author/masquant/dataset").glob("*coco_image.json")
data = json.loads(corpus.read_text())
ids = np.random.default_rng(42).permutation(len(data))[:256].tolist()
paths = [data[i]["image"] for i in ids]
assert len(paths) == len(set(paths)) == 256
selection = {"seed":42, "source_path":str(corpus), "source_records":len(data),
             "source_sha256":sha256(corpus.read_bytes()).hexdigest(), "indices":ids, "image_paths":paths,
             "splitq_git":"ba3a3ed542d2b1516c3cae10ef8b4706dfcdc0a2",
             "scope":"SplitQ release sampling rule applied to MASQuant's available 50,027-record COCO corpus; authors' original file checksum unknown."}
manifest = stage / "selection.json"
if manifest.exists():
    assert json.loads(manifest.read_text()) == selection
else:
    manifest.write_text(json.dumps(selection, indent=2))


def prepare(name):
    rel = Path(name)
    assert rel.parts[:2] == ("coco", "train2017") and len(rel.parts) == 3
    assert len(rel.stem) == 12 and rel.stem.isdecimal() and rel.suffix == ".jpg"
    dest = stage / "images" / rel
    existing = project / "data/calibration" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        temp = dest.with_suffix(".partial")
        if existing.is_file():
            shutil.copyfile(existing, temp)
        else:
            url = "https://s3.amazonaws.com/images.cocodataset.org/train2017/" + rel.name
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=12) as response:
                        temp.write_bytes(response.read())
                    with Image.open(temp) as img:
                        img.verify()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(1)
        with Image.open(temp) as img:
            assert img.format == "JPEG"
            img.load()
        temp.replace(dest)
    with Image.open(dest) as img:
        assert img.format == "JPEG"
        img.load()
        size = img.size
    return {"name":name, "bytes":dest.stat().st_size, "sha256":sha256(dest.read_bytes()).hexdigest(),"size":size}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as executor:
        files = list(executor.map(prepare, paths))
    total = sum(x["bytes"] for x in files)
    output = stage / "images-verified.json"
    partial = output.with_suffix(".partial")
    partial.write_text(json.dumps({"count":len(files), "bytes":total, "files":files}, indent=2))
    partial.replace(output)
    print(len(files), total)
