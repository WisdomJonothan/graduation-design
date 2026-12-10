"""Launch a specified ordered list of evaluation parts for one work dir.

Waits for a free GPU (shared gpu-N.lock + no compute clients + enough free
memory), then runs eval_normalized_full.py for the next pending part, keeping
at most --jobs concurrent parts.  Reuses verified results and bumps the try
number when an attempt directory already exists.

Usage: launch_parts.py --work DIR --parts p1 p2 ... [--jobs 3] [--gpus 0 1 3]
"""
import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

PROJECT = Path("/homeC/wujiaheng/masquant-repro")


def save(path, value):
    p = Path(path)
    t = p.with_suffix(".partial")
    t.write_text(json.dumps(value, indent=2) + "\n")
    t.replace(p)


def read(path):
    return json.loads(Path(path).read_text())


def attempt_dir(work, part):
    base = work / "attempts"
    n = 1
    while True:
        d = base / f"{part}.try{n:03d}"
        if not d.exists():
            return d
        if (d / "results" / "done.json").exists():
            return d  # reuse a completed attempt
        n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--allow-shared", action="store_true")
    a = ap.parse_args()
    work = a.work.resolve()
    spec = read(work / "registered.json")
    locks = work.parent / "masquant-full-groups-20261201"
    active = {}  # part -> (proc, lease, log, gpu, out)
    complete, failed = {}, []
    with (work / "controller.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for part, (p, lease, log, gpu, out) in list(active.items()):
                if p.poll() is None:
                    continue
                log.close()
                lease.close()
                del active[part]
                marker = out / "done.json"
                good = p.returncode == 0 and marker.exists() and read(marker).get("verified")
                save(work / "last-completion.json", {"part": part, "returncode": p.returncode,
                                                     "verified": bool(good), "time": time.strftime("%F %T")})
                if good:
                    complete[part] = str(out)
                else:
                    failed.append(part)
                print(part, "done" if good else "FAILED", flush=True)
            pending = [n for n in a.parts if n not in active and n not in complete and n not in failed]
            if not pending and not active:
                break
            for gpu in a.gpus:
                if not pending or len(active) >= a.jobs:
                    break
                lease = (locks / f"gpu-{gpu}.lock").open("a")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                pre = ["nvidia-smi", "-i", str(gpu)]
                clients = subprocess.check_output(pre + ["--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                                  text=True).strip()
                free = int(subprocess.check_output(pre + ["--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                                   text=True))
                name = pending[0]
                cap = spec["parts"][name]["cap_mib"]
                need = (12800 if a.allow_shared else cap) + 800
                if (clients and not a.allow_shared) or free < need:
                    lease.close()
                    continue
                pending.pop(0)
                attempt = attempt_dir(work, name)
                attempt.mkdir(parents=True, exist_ok=False)
                out = attempt / "results"
                log = (attempt / "evaluation.log").open("x")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(PROJECT / ".hf"),
                           HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TMPDIR=str(work / "tmp"),
                           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTORCH_ALLOC_CONF="expandable_segments:True")
                cmd = [str(PROJECT / ".venv-fa312/bin/python"), "-u", str(work / "eval_normalized_full.py"),
                       "--work", str(work), "--part", name, "--output", str(out)]
                p = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     pass_fds=(controller.fileno(), lease.fileno()))
                active[name] = (p, lease, log, gpu, out)
                print("start", name, "gpu", gpu, str(attempt), flush=True)
            save(work / "status.json", {"phase": "full evaluation",
                                        "active": {n: {"pid": x[0].pid, "gpu": x[3]} for n, x in active.items()},
                                        "complete": complete, "failed": failed,
                                        "time": time.strftime("%F %T")})
            time.sleep(5)
        save(work / "status.json", {"phase": "review required" if failed else "all requested parts complete",
                                    "complete": complete, "failed": failed, "time": time.strftime("%F %T")})


if __name__ == "__main__":
    main()
