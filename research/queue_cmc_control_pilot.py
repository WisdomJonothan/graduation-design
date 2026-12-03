"""Run one frozen CMC rank control, reusing matched completed development controls."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from audit_budget_pilot import paired, read_jsonl


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--rank-map", type=Path, required=True)
    args = parser.parse_args()
    work, stage, rank_map = (value.resolve() for value in (args.work, args.stage, args.rank_map))
    stage.mkdir(exist_ok=True)
    process_lock = (stage / "pilot.lock").open("a")
    fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = work.parent / "masquant-replication128-20261201/plan.json"
    project = Path.home() / "masquant-repro"
    output = stage / "textvqa128"
    while not rank_map.exists():
        time.sleep(30)
    registration = {"rank_map_sha256": hashlib.sha256(rank_map.read_bytes()).hexdigest(),
                    "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
                    "scope": "Exploratory additional comparator on the existing development cohort",
                    "primary_controls": ["uniform", "a4_replay_fitted", "family_shuffled"]}
    if (stage / "pilot-registered.json").exists():
        assert read(stage / "pilot-registered.json") == registration
    else:
        save(stage / "pilot-registered.json", registration)
    while not (output / "done.json").exists():
        if output.exists():
            raise RuntimeError("An incomplete output exists; inspect before recovery")
        started = False
        for gpu in (1, 3, 2, 0):
            with (work.parent / "masquant-full-groups-20261201" / f"gpu-{gpu}.lock").open("a") as device:
                try:
                    fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                free = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                           "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                if free < 13000:
                    continue
                cap = min(12800, free - 1450)
                environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(project / ".hf"),
                               "HF_HUB_OFFLINE": "1", "HF_DATASETS_CACHE": str(work / "datasets-cache"),
                               "TMPDIR": str(work / "tmp"), "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                               "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}
                command = [sys.executable, str(work / "rank-adaptive-stage/eval_budget.py"), "--work", str(work),
                           "--fit-dir", "fit-population", "--method", "group64-modal", "--rank", ".05",
                           "--rank-map", str(rank_map), "--dataset", "textvqa", "--plan", str(plan),
                           "--output", str(output), "--gpu-cap-mib", str(cap), "--fast-decode"]
                print(time.strftime("%F %T"), "rank control GPU", gpu, "cap", cap, flush=True)
                logs = [stage / "textvqa128.log", *[stage / f"textvqa128-attempt{attempt}.log" for attempt in range(2, 20)]]
                log_path = next(path for path in logs if not path.exists())
                with log_path.open("x") as log:
                    process = subprocess.run(command, cwd=project, env=environment, stdout=log, stderr=subprocess.STDOUT)
                if process.returncode:
                    raise RuntimeError("Rank control failed; inspect textvqa128.log")
                started = True
                break
        if not started:
            time.sleep(30)
    expected = read(plan)
    images, grouping = np.unique(expected["image_ids"], return_inverse=True)
    assert len(images) == len(expected["original_doc_ids"]) == 128
    folders = {"spectral": output, "uniform": work / "group64-modal-rank.05-128",
               "a4_replay_fitted": work / "rank-adaptive-stage/textvqa128",
               "family_shuffled": work / "rank-shuffle-stage/textvqa128"}
    protocols, manifests, scores = {}, {}, {}
    for name, folder in folders.items():
        done = read(folder / "done.json")
        assert done["failures"] == 0 and done["cmc_bf16_bytes"] == 262545408
        assert read(folder / "evaluation-plan.json") == expected
        assert not read_jsonl(folder / "failures.jsonl")
        manifests[name] = read(folder / "holdout_manifest.json")
        outcomes = read_jsonl(folder / "per_question_scores.jsonl")
        assert [row["original_doc_id"] for row in outcomes] == expected["original_doc_ids"]
        assert [row["question_id"] for row in outcomes] == expected["question_ids"]
        scores[name] = np.array([row["score"] for row in outcomes])
        official = read(folder / "summary.json")["results"]["textvqa_val"]["exact_match,none"]
        assert np.isclose(scores[name].mean(), official)
        protocols[name] = {key: done[key] for key in
                           ("method", "mode", "dataset", "scales_per_token", "cmc", "rank_ratio",
                            "smoothing_sha256", "mapping_sha256", "dtype", "eos_bias", "max_new_tokens")}
    assert all(value == protocols["uniform"] for value in protocols.values())
    assert all(value == manifests["uniform"] for value in manifests.values())
    report = {"scope": registration["scope"], "questions": 128,
              "scores": {name: float(value.mean() * 100) for name, value in scores.items()},
              "paired": {f"spectral minus {name}": paired(scores["spectral"], values, grouping, len(images))
                         for name, values in scores.items() if name != "spectral"},
              "cmc_bf16_bytes_each": 262545408, "rank_map_sha256": registration["rank_map_sha256"]}
    save(stage / "pilot-paired.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
