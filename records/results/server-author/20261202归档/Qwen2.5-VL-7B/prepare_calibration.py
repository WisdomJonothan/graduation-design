"""Verify the pinned 7B processor and reuse the byte-identical 3B input pipeline."""
import hashlib
import json
from pathlib import Path

root = Path.home() / "masquant-repro"
work = Path("/homeB/wujiaheng/masquant-cal7b-20261201")
meta = json.loads((work / "official-metadata.json").read_text())
assert meta["sha"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5"
expected = {m["rfilename"]: m for m in meta["siblings"]}
small = root / "models/Qwen2.5-VL-3B-Instruct"
report = {"revision": meta["sha"], "preprocessor_files": {}}
for name in ("chat_template.json", "merges.txt", "preprocessor_config.json", "tokenizer.json",
             "tokenizer_config.json", "vocab.json"):
    data = (small / name).read_bytes()
    oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    assert oid == expected[name]["blobId"], name
    report["preprocessor_files"][name] = oid

author_cache = root / "author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
h = hashlib.sha256()
with author_cache.open("rb") as src:
    for block in iter(lambda: src.read(4 << 20), b""):
        h.update(block)
report["inputs_sha256"] = h.hexdigest()
cache = work / "cache/dataloader_Qwen2.5-VL-7B-Instruct_text-vision_128.cache"
cache.parent.mkdir(exist_ok=True)
if not cache.is_symlink():
    cache.symlink_to(author_cache)
assert cache.resolve() == author_cache.resolve()
(work / "verified-inputs.json").write_text(json.dumps(report, indent=2))
