"""Schedule frozen 3B budget comparisons on shared cards and audit task coverage."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


WORK = Path(__file__).resolve().parent
SERVER = WORK.parent
GROUPS = SERVER / "masquant-full-groups-20261201"
PLANS = SERVER / "masquant-full-w4a4-20261201"
PROJECT = Path.home() / "masquant-repro"


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registration():
    prior = read(WORK / "fit/widths.json")
    selected = WORK / "fit-population/widths.json"
    fit = read(selected)
    assert fit["methods"]["modality_equal"] == prior["methods"]["modality_equal"]
    assert fit["scale_budget"] == prior["scale_budget"] == 6552
    assert fit["population_weighted"] and fit["source_token_counts"]["image"] == 43658
    sizes = {"ocrbench": 1000, **{f"text-part{i}": 1250 for i in range(4)}}
    manifests = {part: PLANS / f"{part}-plan.json" for part in sizes}
    assert read(manifests["ocrbench"])["original_doc_ids"] == list(range(1000))
    assert [i for p in sizes if p.startswith("text") for i in read(manifests[p])["original_doc_ids"]] == list(range(5000))
    runner = WORK / "eval_budget_frozen.py"
    return {"fit_dir": "fit-population", "weights_bits": 4, "activation_bits": 4, "cmc_rank": .2,
            "scales_per_token": 6552, "fast_decode": "Validated exact logits and tokens with fallback",
            "primary_comparison": "modality_equal minus population-weighted pooled at the same budget",
            "primary_gate": {"text_gain_pp": 1, "text_ci95_lower_gt": 0, "ocr_diff_pp_min": -1},
            "input_sha256": {str(p): digest(p) for p in [selected, runner, *manifests.values()]},
            "tasks": [{"label": f"full-{method}-{part}", "method": method,
                       "task": "textvqa" if part.startswith("text") else part,
                       "plan": str(manifests[part]), "n": n}
                      for part, n in sizes.items() for method in ("modality_equal", "pooled")]}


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
def cap_for(gpu, task, shared):
    free = free_memory(gpu)
    if shared:
        safe_part = task["label"].endswith(("text-part2", "text-part3"))
        start_mib = int(os.environ.get("MASQUANT_SHARED_START_MIB", "16500"))
        return 10100 if safe_part and free >= start_mib else None
    if task["task"] == "ocrbench":
        return min(20500, free - 1400) if free >= 14600 else None
    return min(17500, free - 1400) if free >= 12300 else None


def validate(target, spec):
    meta = read(target / "done.json")
    assert meta["method"] == spec["method"] and meta["dataset"] == spec["task"]
    assert meta["fit"] == "fit-population" and meta["scales_per_token"] == 6552 and meta["rank_ratio"] == .2
    assert meta["failures"] == 0
    if spec["task"] == "textvqa":
        ids = read(Path(spec["plan"]))["original_doc_ids"]
        assert ids == read(target / "holdout_manifest.json")["original_doc_ids"]
    ids = [json.loads(line)["doc_id"] for line in (target / "predictions.jsonl").read_text().splitlines()]
    assert sorted(ids) == list(range(spec["n"]))
    return meta


def run_one(spec, gpu, cap, shared):
    label = spec["label"]
    for attempt in (1, 2):
        attempt_path = WORK / f"{label}.try{attempt}"
        log_path = WORK / f"{label}.try{attempt}.log"
        if attempt_path.exists() or log_path.exists():
            if (attempt_path / "done.json").exists():
                meta = validate(attempt_path, spec)
                atomic_json(WORK / f"{label}.done", {"path": str(attempt_path), "run": meta})
                return True
            continue
        if attempt == 2:
            last_log = WORK / f"{label}.try1.log"
            if last_log.is_file():
                tail = last_log.read_bytes()[-96000:]
                if b"OutOfMemoryError" in tail and cap < 15500:
                    return False
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(PROJECT / ".hf"),
               "HF_DATASETS_CACHE": str(WORK / "datasets-cache"), "PYTHONUNBUFFERED": "1",
               "PYTORCH_ALLOC_CONF": "expandable_segments:True", "TMPDIR": str(WORK / "tmp"),
               "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        command = [sys.executable, str(WORK / "eval_budget_frozen.py"),
                   "--work", str(WORK), "--method", spec["method"], "--fit-dir", "fit-population",
                   "--dataset", spec["task"], "--plan", spec["plan"], "--output", str(attempt_path),
                   "--gpu-cap-mib", str(cap), "--fast-decode"]
        print(time.strftime("%F %T"), label, "GPU", gpu, "cap", cap, "attempt", attempt, flush=True)
        with log_path.open("x") as log:
            process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if shared:
                guard_mib = int(os.environ.get("MASQUANT_SHARED_GUARD_MIB", "650"))
                while process.poll() is None:
                    if free_memory(gpu) < guard_mib:
                        print(label, "yielded for other CUDA allocations; retry on a clear card", flush=True)
                        log.write("OutOfMemoryError: shared-card guard aborted this attempt\n")
                        log.flush()
                        process.terminate()
                        break
                    time.sleep(3)
            process.wait()
        if process.returncode == 0:
            meta = validate(attempt_path, spec)
            atomic_json(WORK / f"{label}.done", {"path": str(attempt_path), "run": meta})
        else:
            print(label, "exit", process.returncode, "see", log_path, flush=True)
        return True
    atomic_json(WORK / f"{label}.failed", {"attempts": 2})
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--share-splitq-pid", type=int)
    args = parser.parse_args()
    manifest = WORK / "full-registered.json"
    protocol = registration()
    if args.register:
        with manifest.open("x") as out:
            json.dump(protocol, out, indent=2)
        print(f"Registered {len(protocol['tasks'])} frozen tasks", flush=True)
        return
    if args.gpu is None:
        parser.error("GPU required for worker")
    assert protocol == read(manifest)
    shared_pid = args.share_splitq_pid
    if shared_pid is not None and args.gpu != 1:
        parser.error("SplitQ shared lane is restricted to GPU 1")
    card_lock = "gpu-1-extra.lock" if shared_pid else f"gpu-{args.gpu}.lock"
    while True:
        if shared_pid:
            command = Path(f"/proc/{shared_pid}/cmdline")
            if not command.exists() or b"run_splitq_default.py" not in command.read_bytes():
                return
        remaining = [t for t in protocol["tasks"]
                     if not any((WORK / f"{t['label']}.{suffix}").exists() for suffix in ("done", "failed"))]
        if not remaining:
            return
        ran = False
        for task in remaining:
            with (WORK / f"{task['label']}.lock").open("a") as task_lock:
                if not claim(task_lock) or (WORK / f"{task['label']}.done").exists():
                    continue
                with (GROUPS / card_lock).open("a") as gpu_lock:
                    if not claim(gpu_lock):
                        break
                    cap = cap_for(args.gpu, task, bool(shared_pid))
                    if cap and run_one(task, args.gpu, cap, bool(shared_pid)):
                        ran = True
                        break
        if not ran:
            time.sleep(25)


if __name__ == "__main__":
    main()

