"""Run and audit the fixed-rank comparison when the primary 3B gate finishes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from fit_widths import sha256
from queue_full_budget import GROUPS, PROJECT, WORK, atomic_json, claim, free_memory, read


STAGE = Path(__file__).resolve().parent
PARTS = ("ocrbench", "text-part0", "text-part1", "text-part2", "text-part3")
MARGIN = -2.0


def run_part(part, gpu, capacity, frozen):
    name = f"rank05-full-{part}"
    out = WORK / name
    expected = "ocrbench" if part == "ocrbench" else "textvqa"
    plan = Path(frozen["plans"][part]["path"])
    if sha256(plan) != frozen["plans"][part]["sha256"] or sha256(STAGE / "eval_budget.py") != frozen["evaluator_sha256"]:
        raise RuntimeError(f"Frozen evaluation inputs changed for {part}")
    command = [
        sys.executable, str(STAGE / "eval_budget.py"), "--work", str(WORK), "--fit-dir", "fit-population",
        "--method", "group64-modal", "--rank", ".05", "--dataset", expected, "--plan", str(plan),
        "--output", str(out), "--gpu-cap-mib", str(min(20500, capacity - 1450)), "--fast-decode",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(PROJECT / ".hf"),
           "HF_DATASETS_CACHE": str(WORK / "datasets-cache"), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4",
           "TMPDIR": str(WORK / "tmp"), "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    print(time.strftime("%F %T"), name, "GPU", gpu, flush=True)
    with (WORK / f"{name}.log").open("x") as log:
        result = subprocess.run(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        atomic_json(STAGE / f"{name}.failed.json", {"returncode": result.returncode, "log": str(WORK / f"{name}.log")})
    else:
        done = read(out / "done.json")
        assert done["rank_ratio"] == .05 and done["cmc_bf16_bytes"] == frozen["candidate_cmc_bytes"]
        assert done["scales_per_token"] == 13104 and not done["failures"]


def worker(gpu, frozen):
    while True:
        pending = [part for part in PARTS if not (WORK / f"rank05-full-{part}/done.json").is_file()
                   and not (STAGE / f"rank05-full-{part}.failed.json").exists()]
        if not pending:
            return
        ran = False
        with (GROUPS / f"gpu-{gpu}.lock").open("a") as device_lock:
            if claim(device_lock):
                free = free_memory(gpu)
                for part in pending:
                    floor = 11500 if part.endswith(("part2", "part3")) else 21000
                    if free < floor:
                        continue
                    name = f"rank05-full-{part}"
                    with (STAGE / f"{name}.lock").open("a") as task_lock:
                        if claim(task_lock) and not (WORK / name).exists():
                            run_part(part, gpu, free, frozen)
                            ran = True
                            break
        if not ran:
            time.sleep(30)


def audit(frozen):
    sys.path.insert(0, str(GROUPS))
    import aggregate

    images, questions = aggregate.prepare()
    result = {"comparison": "group64 with the original image/text orders; rank .05 minus rank .2",
              "frozen_settings": frozen, "tasks": {}}
    for task, image_ids in images.items():
        parts = ("ocrbench",) if task == "ocrbench" else PARTS[1:]
        candidate, control = [], []
        for part in parts:
            selected = WORK / f"rank05-full-{part}"
            baseline = GROUPS / f"calA8-modal-{part}.try1"
            assert not (selected / "failures.jsonl").read_text().strip()
            assert not (baseline / "failures.jsonl").read_text().strip()
            if task == "textvqa":
                expected_ids = read(Path(frozen["plans"][part]["path"]))["original_doc_ids"]
                assert read(selected / "holdout_manifest.json")["original_doc_ids"] == expected_ids
                assert read(baseline / "holdout_manifest.json")["original_doc_ids"] == expected_ids
            else:
                def read_docs(directory):
                    samples = sorted(read(directory / "samples.json")["ocrbench"], key=lambda row: row["doc_id"])
                    return [row["doc"] for row in samples]
                assert read_docs(selected) == read_docs(baseline)
            candidate.extend(aggregate.load_scores({"task": task}, selected, questions))
            control.extend(aggregate.load_scores({"task": task}, baseline, questions))
        assert len(candidate) == len(control) == len(image_ids)
        contrast = aggregate.paired(np.subtract(candidate, control), image_ids)
        result["tasks"][task] = {"n": len(image_ids), "candidate_score": 100 * float(np.mean(candidate)),
                                 "control_score": 100 * float(np.mean(control)),
                                 "paired": contrast, "lower_ci_above_margin": contrast["image_bootstrap_95ci_pp"][0] > MARGIN}
    result["both_tasks_above_margin"] = all(task["lower_ci_above_margin"] for task in result["tasks"].values())
    atomic_json(STAGE / "rank05-full-paired.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    manifest = STAGE / "rank05-registered.json"
    if args.register:
        full = read(WORK / "full-registered.json")
        plans = {r["label"].removeprefix("full-pooled-"): Path(r["plan"])
                 for r in full["tasks"] if r["method"] == "pooled"}
        checkpoint = read(WORK / "cmc-rank-replay.json")["stats"]
        data = {"plans": {key: {"path": str(p), "sha256": sha256(p)} for key, p in plans.items()},
                "evaluator_sha256": sha256(STAGE / "eval_budget.py"),
                "candidate_cmc_bytes": checkpoint["0.05"]["bf16_runtime_bytes"],
                "control_cmc_bytes": checkpoint["0.2"]["bf16_runtime_bytes"],
                "noninferiority_margin_pp": MARGIN}
        with manifest.open("x") as output:
            json.dump(data, output, indent=2)
        return
    frozen = read(manifest)
    assert frozen["noninferiority_margin_pp"] == MARGIN
    primary = WORK / "full-primary-decision.json"
    while not primary.exists():
        time.sleep(45)
    if read(primary)["passed"]:
        print("Primary passed. The rank comparison remains registered.", flush=True)
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(worker, gpu, frozen) for gpu in (0, 1, 2, 3)]
        for task in tasks:
            task.result()
    failed = list(STAGE.glob("rank05-full-*.failed.json"))
    if failed:
        raise RuntimeError(f"A completed rank shard requires review: {failed}")
    audit(frozen)


if __name__ == "__main__":
    main()
