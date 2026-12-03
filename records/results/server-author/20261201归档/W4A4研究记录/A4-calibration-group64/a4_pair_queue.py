"""Run only missing A4-calibrated group comparisons on unoccupied GPU 0 or 2."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


project = Path.home() / "masquant-repro"
work = Path(__file__).resolve().parent
cpu_python = project / ".venv-fa312/bin/python"
groups = Path("/homeB/wujiaheng/masquant-full-groups-20261201")
confirmation = Path("/homeB/wujiaheng/masquant-replication128-20261201")
development = project / "results/w4a4-clip-20261201"
prior = {0: 1200552, 2: 1200584}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def register():
    scales, = (project / "results/w4a4-work/training").rglob("mas_parameters.pth")
    cmc = project / "results/w4a4-work/cmc-rank02.pt"
    inputs = {"scales": str(scales), "cmc": str(cmc), "scales_sha256": sha(scales), "cmc_sha256": sha(cmc)}
    paired = {"scope": "A4 calibration scales and A4 CMC versus previously measured A8 calibration scales and A8 CMC. These change together. All resulting models use W4A4.",
              "inputs": inputs, "comparison_group_code_sha256": sha(project / "group_a4.py"),
              "runner_sha256": sha(work / "cal_a4_group_eval.py"),
              "plans": {}, "comparators": {}}
    for size, source in [(32, development), (128, confirmation)]:
        plan = source / "plan.json"
        ids = load(plan)["original_doc_ids"]
        assert len(ids) == len(set(ids)) == size
        paired["plans"][str(size)] = {"path": str(plan), "sha256": sha(plan)}
        for method in ["native", "calA8-per-token", "calA8-group64", "calA8-shared", "calA8-modal"]:
            result = source / method / "summary.json"
            rows = [json.loads(l) for l in (source / method / "per_question_scores.jsonl").read_text().splitlines()]
            assert [r["original_doc_id"] for r in rows] == ids
            paired["comparators"][f"{size}-{method}"] = {"path": str(result), "score":
                load(result)["results"]["textvqa_val"]["exact_match,none"]}
    path = work / "registered.json"
    if path.exists():
        assert load(path) == paired
    else:
        path.write_text(json.dumps(paired, indent=2))


def idle(gpu):
    prior_cmd = Path(f"/proc/{prior[gpu]}/cmdline")
    if prior_cmd.exists() and b"full_strict_worker.py" in prior_cmd.read_bytes():
        return False
    def query(flag):
        return subprocess.check_output(["nvidia-smi", "-i", str(gpu), flag, "--format=csv,noheader,nounits"],
                                       text=True).strip()
    return not query("--query-compute-apps=pid") and int(query("--query-gpu=memory.free")) > 22000


def attempt(method, size, gpu, manifest):
    key = f"{method}-{size}"
    if (work / (key + ".done.json")).exists():
        return
    plan_entry = manifest["plans"].get(str(size))
    if plan_entry:
        plan = Path(plan_entry["path"])
        assert sha(plan) == plan_entry["sha256"]
    for attempt_no in (1, 2):
        out = work / f"{key}.try{attempt_no}"
        logpath = work / f"{key}.try{attempt_no}.log"
        marker = (work / "mapping.pt") if method == "calibrate" else (out / "summary.json")
        if not marker.exists() and not logpath.exists():
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
                   "HF_DATASETS_CACHE": str(work / "datasets-cache"), "HF_HOME": str(project / ".hf"),
                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            cmd = [str(cpu_python), str(work / "cal_a4_group_eval.py"), "--work", str(work), "--variant", method,
                   "--output", str(out)]
            if plan_entry:
                cmd += ["--plan", str(plan)]
            print(time.strftime("%F %T"), "start", key, gpu, attempt_no, flush=True)
            with logpath.open("x") as stream:
                result = subprocess.run(cmd, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                print(time.strftime("%F %T"), "exit", key, result.returncode, flush=True)
                return
        if marker.exists():
            record = {"output": str(out), "method": method, "count": size}
            if plan_entry:
                rows = [json.loads(l) for l in (out / "per_question_scores.jsonl").read_text().splitlines()]
                assert [r["original_doc_id"] for r in rows] == load(plan)["original_doc_ids"]
                score = load(marker)["results"]["textvqa_val"]["exact_match,none"]
                assert abs(score - sum(r["score"] for r in rows) / size) < 1e-9
                record.update(score=score, positives=sum(r["score"] > 0 for r in rows),
                              failures=len((out / "failures.jsonl").read_text().splitlines()))
            (work / (key + ".done.json")).write_text(json.dumps(record, indent=2))
            return
    (work / (key + ".failed")).write_text("Two attempts preserved. Inspect logs.\n")


def queue():
    manifest = load(work / "registered.json")
    jobs = [("group64", 32), ("calibrate", 0), ("shared", 32), ("modal", 32)]
    jobs.extend((variant, 128) for variant in ("group64", "shared", "modal"))
    for method, size in jobs:
        if method in ["shared", "modal"] and not (work / "mapping.pt").is_file():
            continue
        if size == 128:
            small = work / (method + "-32.done.json")
            if not small.is_file() or load(small)["positives"] < 2:
                continue
        key = f"{method}-{size}"
        while not (work / (key + ".done.json")).is_file() and not (work / (key + ".failed")).exists():
            for gpu in (0, 2):
                if not idle(gpu):
                    continue
                with (groups / f"gpu-{gpu}.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if idle(gpu):
                        attempt(method, size, gpu, manifest)
                        break
            else:
                time.sleep(25)
    print(time.strftime("%F %T"), "registered queue finished", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    args = p.parse_args()
    if args.register:
        register()
    else:
        with (work / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue()
