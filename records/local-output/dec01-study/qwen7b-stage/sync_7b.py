"""Mirror completed small reports and current 7B progress logs to the local project."""
import contextlib
import hashlib
import json
import msvcrt
from pathlib import Path
import sys
import time
import paramiko

from stage_qwen7b import ssh_open


work = "/homeB/wujiaheng/masquant-cal7b-20261201"
archive = Path("D:/MASQuant复现/results/server-author/20261202归档/Qwen2.5-VL-7B")
progress = ["cpu-real-layer0.json", "queue.log", "verified-inputs.json", "activation.log",
            "bf16.log", "train.log", "native.log", "paired.log", "bound7/queue.log",
            "bound7/build.log", "bound7/prepare.log", "bound7/eval.log", "bound7/manifest.json",
            "bound7/complete.json", "bound7/scale-audit.json", "bound7/whitening-checks.jsonl"]
files_per_run = ["samples.json", "summary.json", "predictions.jsonl", "token_trace.jsonl",
                 "failures.jsonl", "per_question_scores.jsonl", "evaluation-plan.json", "bf16_equivalence.json"]
for label in ["bf16", "native", "bound7"]:
    progress.extend(label + "-textvqa128/" + name for name in files_per_run)
progress.append("paired-report.json")


def sync_one(sftp, rel, cached):
    src = work + "/" + rel
    try:
        attrs = sftp.stat(src)
    except FileNotFoundError:
        return
    dest = archive / rel
    signature = (attrs.st_size, attrs.st_mtime)
    if signature == cached.get(rel) and dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".receiving")
    remaining = attrs.st_size
    with sftp.open(src, "rb") as remote, temp.open("wb") as local:
        while remaining:
            block = remote.read(min(1 << 20, remaining))
            if not block:
                raise EOFError("remote file changed during read")
            local.write(block)
            remaining -= len(block)
    if dest.suffix == ".json":
        try:
            json.loads(temp.read_bytes())
        except ValueError:
            return
    temp.replace(dest)
    cached[rel] = signature


def main():
    secret = sys.stdin.readline().rstrip("\r\n")
    archive.mkdir(parents=True, exist_ok=True)
    cached = {}
    with (archive / "archive.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        while True:
            try:
                with contextlib.closing(ssh_open(secret)) as client, client.open_sftp() as sftp:
                    for rel in progress:
                        sync_one(sftp, rel, cached)
                    if (archive / "paired-report.json").is_file():
                        manifest = {}
                        for rel in cached:
                            item = archive / rel
                            manifest[rel] = hashlib.sha256(item.read_bytes()).hexdigest()
                        (archive / "artifact-sha256.json").write_text(json.dumps(manifest, indent=2))
                        return
            except (paramiko.SSHException, EOFError, OSError) as error:
                print("reconnect", type(error).__name__, flush=True)
            time.sleep(90)


if __name__ == "__main__":
    main()
