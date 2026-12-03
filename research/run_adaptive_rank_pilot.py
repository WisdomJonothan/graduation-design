"""Test reallocated CMC ranks against uniform ranks on the same 128 TextVQA images."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from audit_budget_pilot import paired, read_jsonl
from queue_full_budget import GROUPS, PROJECT, WORK, atomic_json, claim, free_memory, read


STAGE = Path(__file__).resolve().parent
OUTPUT = STAGE / "textvqa128"
RANKS = WORK / "rank-fast-stage/adaptive-rank-replay.json"
PLAN = WORK.parent / "masquant-replication128-20261201/plan.json"


def evaluate(gpu, cap, shared):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(PROJECT / ".hf"),
           "HF_DATASETS_CACHE": str(WORK / "datasets-cache"), "HF_HUB_OFFLINE": "1",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TMPDIR": str(WORK / "tmp"),
           "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    args = [sys.executable, str(STAGE / "eval_budget.py"), "--work", str(WORK),
            "--fit-dir", "fit-population", "--method", "group64-modal", "--rank", ".05", "--rank-map", str(RANKS),
            "--dataset", "textvqa", "--plan", str(PLAN), "--output", str(OUTPUT),
            "--gpu-cap-mib", str(cap), "--fast-decode"]
    print(time.strftime("%F %T"), "adaptive-rank pilot", "GPU", gpu, "cap MiB", cap, flush=True)
    with (STAGE / "textvqa128.log").open("x") as log:
        process = subprocess.Popen(args, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
        while shared and process.poll() is None:
            if free_memory(gpu) < 1700:
                print("Stopped the pilot to release shared memory", flush=True)
                process.terminate()
                break
            time.sleep(4)
        if process.wait() != 0:
            raise RuntimeError("Pilot interrupted or failed; see textvqa128.log")


def queue(shared_pid):
    while not (OUTPUT / "done.json").is_file():
        if OUTPUT.exists():
            raise RuntimeError("Inspect the incomplete pilot before retrying")
        lanes = [(gpu, f"gpu-{gpu}.lock", 10800, False) for gpu in (0, 2, 3, 1)]
        if shared_pid:
            process = Path(f"/proc/{shared_pid}")
            if process.exists() and process.stat().st_uid == os.getuid():
                try:
                    args = (process / "cmdline").read_bytes().split(b"\x00")
                except FileNotFoundError:
                    args = []
                if b"run_splitq_default.py" in args:
                    lanes.append((1, "gpu-1-extra.lock", 14500, True))
        for gpu, lock, threshold, shared in lanes:
            with (GROUPS / lock).open("a") as device:
                if claim(device):
                    free = free_memory(gpu)
                    if free >= threshold:
                        evaluate(gpu, 10100 if shared else min(12800, free - 1450), shared)
                        break
        else:
            time.sleep(30)


def audit():
    control = WORK / "group64-modal-rank.05-128"
    plan = read(PLAN)
    images, grouping = np.unique(plan["image_ids"], return_inverse=True)
    assert len(images) == len(plan["original_doc_ids"]) == 128
    meta = read(OUTPUT / "done.json")
    previous = read(control / "done.json")
    keys = ("method", "mode", "dataset", "scales_per_token", "cmc", "rank_ratio", "smoothing_sha256",
            "mapping_sha256", "dtype", "eos_bias", "max_new_tokens")
    assert all(meta[k] == previous[k] for k in keys)
    assert meta["cmc_bf16_bytes"] == read(RANKS)["budget_bf16_bytes"]
    assert read(OUTPUT / "holdout_manifest.json") == read(control / "holdout_manifest.json")
    vectors = {}
    for label, folder in (("adaptive", OUTPUT), ("uniform", control)):
        assert read(folder / "evaluation-plan.json") == plan
        assert not read_jsonl(folder / "failures.jsonl")
        rows = read_jsonl(folder / "per_question_scores.jsonl")
        assert [r["original_doc_id"] for r in rows] == plan["original_doc_ids"]
        assert [r["question_id"] for r in rows] == plan["question_ids"]
        scores = np.array([r["score"] for r in rows])
        official = read(folder / "summary.json")["results"]["textvqa_val"]["exact_match,none"]
        assert np.isclose(scores.mean(), official)
        vectors[label] = scores
    outcome = {"n": 128, "images": len(images), "budget_bf16_bytes": meta["cmc_bf16_bytes"],
               "scores": {label: 100 * float(v.mean()) for label, v in vectors.items()},
               "adaptive_minus_uniform": paired(vectors["adaptive"], vectors["uniform"], grouping, len(images)),
               "scope": "Same W4A4 group64 image/text ordering. Changes only the per-projection CMC ranks."}
    atomic_json(STAGE / "textvqa128-paired.json", outcome)
    print(json.dumps(outcome, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share-splitq-pid", type=int)
    args = parser.parse_args()
    if not RANKS.is_file():
        raise FileNotFoundError(RANKS)
    queue(args.share_splitq_pid)
    audit()


if __name__ == "__main__":
    main()
