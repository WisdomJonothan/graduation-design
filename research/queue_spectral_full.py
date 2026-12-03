"""Run the frozen exploratory full spectral CMC allocation comparator."""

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
MARGIN = 0.0


def run_part(part, gpu, capacity, frozen, shared):
    name = f"spectral-full-{part}"
    out = WORK / name
    expected = "ocrbench" if part == "ocrbench" else "textvqa"
    plan = Path(frozen["plans"][part]["path"])
    if sha256(plan) != frozen["plans"][part]["sha256"] or sha256(STAGE / "eval_budget.py") != frozen["evaluator_sha256"]:
        raise RuntimeError(f"Frozen evaluation inputs changed for {part}")
    short = part.endswith(("part2", "part3"))
    cap = 10100 if shared or (gpu == 1 and short) else min(20500, capacity - 1450)
    command = [
        sys.executable, str(STAGE / "eval_budget.py"), "--work", str(WORK), "--fit-dir", "fit-population",
        "--method", "group64-modal", "--rank", ".05", "--rank-map", str(WORK / "spectral-rank-stage/rank-map.json"), "--dataset", expected, "--plan", str(plan),
        "--output", str(out), "--gpu-cap-mib", str(cap), "--fast-decode",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(PROJECT / ".hf"),
           "HF_DATASETS_CACHE": str(WORK / "datasets-cache"), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4",
           "TMPDIR": str(WORK / "tmp"), "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    print(time.strftime("%F %T"), name, "GPU", gpu, flush=True)
    with (WORK / f"{name}.log").open("x") as log:
        process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
        while shared and process.poll() is None:
            if free_memory(gpu) < 1700:
                print(name, "yielded for shared GPU memory", flush=True)
                process.terminate()
                break
            time.sleep(4)
        status = process.wait()
    if status != 0:
        atomic_json(STAGE / f"{name}.failed.json", {"returncode": status, "log": str(WORK / f"{name}.log")})
    else:
        done = read(out / "done.json")
        assert done["rank_ratio"] == .05 and done["cmc_bf16_bytes"] == frozen["candidate_cmc_bytes"]
        assert done["scales_per_token"] == 13104 and not done["failures"]


def shared_splitq(pid):
    if pid is None:
        return False
    root = Path(f"/proc/{pid}")
    try:
        return root.stat().st_uid == os.getuid() and b"run_splitq_default.py" in (root / "cmdline").read_bytes().split(b"\x00")
    except FileNotFoundError:
        return False


def worker(gpu, frozen, splitq_pid):
    inherited = STAGE / "adopted-running.json"
    if inherited.exists():
        legacy = read(inherited).get(str(gpu))
        if legacy:
            process = Path(f"/proc/{legacy['pid']}")
            while process.exists():
                try:
                    command = (process / "cmdline").read_bytes()
                except FileNotFoundError:
                    break
                if not command:
                    break
                if legacy["output"].encode() not in command:
                    raise RuntimeError("Adopted PID now identifies another process")
                time.sleep(10)
            if not (Path(legacy["output"]) / "done.json").exists():
                raise RuntimeError(f"Preserved running shard needs review: {legacy['output']}")
    while True:
        pending = [part for part in PARTS if not (WORK / f"spectral-full-{part}/done.json").is_file()
                   and not (STAGE / f"spectral-full-{part}.failed.json").exists()]
        if not pending:
            return
        ran = False
        lanes = [(f"gpu-{gpu}.lock", False)]
        if gpu == 1 and shared_splitq(splitq_pid):
            lanes.append(("gpu-1-extra.lock", True))
        for lock, shared in lanes:
            with (GROUPS / lock).open("a") as device_lock:
                if not claim(device_lock):
                    continue
                free = free_memory(gpu)
                for part in pending:
                    short = part.endswith(("part2", "part3"))
                    if shared and not short:
                        continue
                    floor = (14500 if shared else 11500) if short else 21000
                    if free < floor:
                        continue
                    name = f"spectral-full-{part}"
                    with (STAGE / f"{name}.lock").open("a") as task_lock:
                        if claim(task_lock) and not (WORK / name).exists():
                            run_part(part, gpu, free, frozen, shared)
                            ran = True
                            break
                if ran:
                    break
        if not ran:
            time.sleep(30)


def audit(frozen):
    sys.path.insert(0, str(GROUPS))
    import aggregate

    images, questions = aggregate.prepare()
    result = {"comparison": "Normalized whitened CMC spectral ranks minus uniform .05; exploratory full comparison after the development pilot",
              "frozen_settings": frozen, "tasks": {}}
    for task, image_ids in images.items():
        parts = ("ocrbench",) if task == "ocrbench" else PARTS[1:]
        candidate, control = [], []
        for part in parts:
            selected = WORK / f"spectral-full-{part}"
            baseline = WORK / f"rank05-full-{part}"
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
    result["improvement_gate"] = (result["tasks"]["textvqa"]["paired"]["gain_pp"] >= 1 and result["tasks"]["textvqa"]["paired"]["image_bootstrap_95ci_pp"][0] > 0 and result["tasks"]["ocrbench"]["paired"]["gain_pp"] >= -1)
    atomic_json(STAGE / "spectral-full-paired.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--share-splitq-pid", type=int)
    args = parser.parse_args()
    manifest = STAGE / "spectral-registered.json"
    if args.register:
        full = read(WORK / "full-registered.json")
        plans = {r["label"].removeprefix("full-pooled-"): Path(r["plan"])
                 for r in full["tasks"] if r["method"] == "pooled"}
        checkpoint = read(WORK / "cmc-rank-replay.json")["stats"]
        data = {"plans": {key: {"path": str(p), "sha256": sha256(p)} for key, p in plans.items()},
                "evaluator_sha256": sha256(STAGE / "eval_budget.py"),
                "candidate_cmc_bytes": checkpoint["0.05"]["bf16_runtime_bytes"],
                "control_cmc_bytes": checkpoint["0.05"]["bf16_runtime_bytes"],
                "scope": "Exploratory full control after existing development pilot; original fitted-vs-uniform primary is unchanged", "noninferiority_margin_pp": MARGIN, "descriptive_previous_thresholds": {"text_gain_pp": 1.0, "text_ci_lower_gt": 0, "ocr_gain_pp_min": -1.0}, "rank_map_sha256": sha256(WORK / "spectral-rank-stage/rank-map.json")}
        with manifest.open("x") as output:
            json.dump(data, output, indent=2)
        return
    frozen = read(manifest)
    assert sha256(WORK / "spectral-rank-stage/rank-map.json") == frozen["rank_map_sha256"]
    assert frozen["noninferiority_margin_pp"] == MARGIN
    print("Exploratory frozen spectral comparator; no new confirmatory gate is registered.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(worker, gpu, frozen, args.share_splitq_pid) for gpu in (0, 1, 2, 3)]
        for task in tasks:
            task.result()
    failed = list(STAGE.glob("spectral-full-*.failed.json"))
    if failed:
        raise RuntimeError(f"A completed rank shard requires review: {failed}")
    audit(frozen)


if __name__ == "__main__":
    main()
