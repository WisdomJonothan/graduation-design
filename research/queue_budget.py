"""Run the 32- and 128-question width pilot across the allowed GPU pool."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


WORK = Path(__file__).resolve().parent
SERVER = WORK.parent
PROJECT = Path.home() / "masquant-repro"
GROUPS = SERVER / "masquant-full-groups-20261201"
PLAN = {
    32: PROJECT / "results/w4a4-clip-20261201/plan.json",
    128: SERVER / "masquant-replication128-20261201/plan.json",
}
METHODS = ("uniform128", "shuffle", "pooled", "modality_equal")


def claim(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def free_memory(gpu):
    return int(subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits",
    ], text=True).strip())


def run_one(label, method, limit, gpu):
    for attempt in (1, 2):
        target = WORK / f"{label}.try{attempt}"
        log = target.with_suffix(".try" + str(attempt) + ".log")
        if (target / "done.json").is_file():
            (WORK / f"{label}.done").write_text(str(target) + "\n")
            return
        if target.exists() or log.exists():
            continue
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(PROJECT / ".hf"),
               "HF_DATASETS_CACHE": str(WORK / "datasets-cache"), "PYTHONUNBUFFERED": "1",
               "PYTORCH_ALLOC_CONF": "expandable_segments:True", "TMPDIR": str(WORK / "tmp"),
               "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        args = [sys.executable, str(WORK / "eval_budget.py"), "--work", str(WORK),
                "--method", method, "--plan", str(PLAN[limit]), "--output", str(target)]
        if method == "uniform128" and limit == 32:
            args.append("--verify")
        print(time.strftime("%F %T"), "start", label, f"GPU {gpu}", "attempt", attempt, flush=True)
        with log.open("x") as stream:
            job = subprocess.run(args, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if job.returncode == 0 and (target / "done.json").is_file():
            (WORK / f"{label}.done").write_text(str(target) + "\n")
        else:
            print(label, "exit", job.returncode, "see", log, flush=True)
        return
    (WORK / f"{label}.failed").write_text("Both attempts exhausted. Inspect logs and outputs.\n")


def main():
    card_ids = [int(item) for item in sys.argv[1:]]
    if not card_ids:
        raise SystemExit("Pass the permitted device indices")
    while not (WORK / "fit/widths.json").is_file():
        time.sleep(10)
    for count in (32, 128):
        ids = json.loads(PLAN[count].read_text())["original_doc_ids"]
        assert len(ids) == len(set(ids)) == count
        while True:
            pending = False
            ran = False
            for method in METHODS:
                label = f"{method}-{count}"
                if (WORK / f"{label}.failed").exists():
                    raise RuntimeError(f"Pilot failed: {label}")
                if (WORK / f"{label}.done").exists():
                    continue
                pending = True
                with (WORK / f"{label}.lock").open("a") as task:
                    if not claim(task) or (WORK / f"{label}.done").exists():
                        continue
                    for gpu in card_ids:
                        with (GROUPS / f"gpu-{gpu}.lock").open("a") as guard:
                            if claim(guard) and free_memory(gpu) >= 14400:
                                run_one(label, method, count, gpu)
                                ran = True
                                break
                if ran:
                    break
            if not pending:
                break
            if not ran:
                time.sleep(20)
        print(f"Completed the paired {count}-question pilot", flush=True)


if __name__ == "__main__":
    main()
