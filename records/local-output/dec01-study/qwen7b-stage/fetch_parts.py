"""Resume the five official Qwen weight shards via byte ranges and verify their pinned hashes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import requests

from stage_qwen7b import LOCAL, META, REPO, REV, local_structure, valid


CHUNK = 16 * 1024 * 1024
SOURCES = [f"https://www.modelscope.cn/models/{REPO}/resolve/master/",
           f"https://huggingface.co/{REPO}/resolve/{REV}/"]


def get_range(name, start, end, size):
    for attempt in range(12):
        base = SOURCES[0] if attempt % 4 != 3 else SOURCES[1]
        try:
            headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with requests.get(base + name, headers=headers, params={"offset": start, "end": end},
                              timeout=(12, 40), stream=True) as response:
                response.raise_for_status()
                expected = f"bytes {start}-{end}/{size}"
                if response.status_code == 206 and response.headers.get("Content-Range") != expected:
                    raise ValueError("server returned a mismatched byte range")
                if response.status_code != 206 and (response.status_code != 200 or start or end + 1 != size):
                    raise ValueError("server did not honor the range")
                buf = bytearray()
                for block in response.iter_content(chunk_size=512 * 1024):
                    buf.extend(block)
                    if len(buf) > end - start + 1:
                        raise ValueError("unexpected response body size")
            if len(buf) != end - start + 1:
                raise ValueError("short range")
            return buf
        except (ValueError, requests.RequestException) as error:
            print("retry", name, start, attempt + 1, type(error).__name__, flush=True)
            if attempt == 11:
                raise
            time.sleep(min(attempt + 1, 5))


def download_file(meta):
    name, size = meta["rfilename"], meta["size"]
    target = LOCAL / name
    if valid(target, meta):
        return
    if target.exists():
        raise ValueError(f"Pinned hash mismatch in existing file {name}")
    partial = LOCAL / (name + ".ranges.partial")
    state = LOCAL / (name + ".ranges.json")
    complete = set(json.loads(state.read_text()) if state.exists() else [])
    n = (size + CHUNK - 1) // CHUNK
    if not partial.exists():
        assert not complete
        with partial.open("xb") as writer:
            writer.truncate(size)
    assert partial.stat().st_size == size
    starts = [k for k in range(n) if k not in complete]
    def fetch(k):
        start = k * CHUNK
        data = get_range(name, start, min(start + CHUNK, size) - 1, size)
        with partial.open("r+b", buffering=0) as writer:
            writer.seek(start)
            assert writer.write(data) == len(data)
        return k
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(fetch, k) for k in starts]
        for future in as_completed(futures):
            k = future.result()
            complete.add(k)
            tmp = state.with_suffix(".writing")
            tmp.write_text(json.dumps(sorted(complete)))
            tmp.replace(state)
            if len(complete) % 16 == 0 or len(complete) == n:
                print(name, len(complete), "/", n, flush=True)
    assert len(complete) == n
    if not valid(partial, meta):
        raise ValueError(f"Completed file {name} differs from the pinned upstream hash")
    partial.rename(target)
    print("verified", name, flush=True)


def main():
    import msvcrt
    LOCAL.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(META.read_text())
    assert metadata["sha"] == REV
    files = [m for m in metadata["siblings"] if m["rfilename"] != ".gitattributes"]
    with (LOCAL / "ranges.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for meta in sorted(files, key=lambda m: m["size"] > 100 * 1024 * 1024):
            download_file(meta)
        manifest = {"repo": REPO, "revision": REV, "structure": local_structure(),
                    "files": {m["rfilename"]: {"size": m["size"], "sha256":
                              m["lfs"]["sha256"] if m.get("lfs") else
                              hashlib.sha256((LOCAL / m["rfilename"]).read_bytes()).hexdigest()} for m in files}}
        (LOCAL / "verified-manifest.json").write_text(json.dumps(manifest, indent=2))
        print("ALL LOCAL FILES VERIFIED", flush=True)


if __name__ == "__main__":
    main()
