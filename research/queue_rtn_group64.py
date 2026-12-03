"""Queue matched no-smoothing/no-CMC controls under the same 128-question plan."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


STAGE = Path(__file__).resolve().parent
BUDGET = STAGE.parent / "masquant-budget-20261202"
BRIDGE = STAGE.parent / "masquant-splitq-bridge128-20261203"
PROJECT = Path.home() / "masquant-repro"


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    part = path.with_suffix(".partial")
    part.write_text(json.dumps(data, indent=2) + "\n")
    part.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bounded_bridge_peer(gpu):
    reference = BRIDGE / "isolated-w8a8/intervention-done.json"
    if not reference.exists() or read(reference)["peak_allocated_mib"] > 11000:
        return False
    pids = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    if len(pids) != 1:
        return False
    process = Path("/proc") / pids[0]
    try:
        command = (process / "cmdline").read_bytes().split(b"\x00")
        own = process.stat().st_uid == os.getuid()
    except FileNotFoundError:
        return False
    return own and str(BRIDGE / "eval_splitq_isolation.py").encode() in command


def launch(label, command):
    while True:
        lanes = [(2, "gpu-2-rtn-extra.lock", True)] + [(gpu, f"gpu-{gpu}.lock", False) for gpu in (2, 1, 3, 0)]
        for gpu, lock_name, shared in lanes:
            with (STAGE.parent / "masquant-full-groups-20261201" / lock_name).open("a") as device:
                try:
                    fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if shared and not bounded_bridge_peer(gpu):
                    continue
                free = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
                                                   "--format=csv,noheader,nounits"], text=True).strip())
                if free < (11000 if shared else 13000):
                    continue
                cap = 8500 if shared else min(12800, free - 1450)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
                       "HF_HOME": str(PROJECT / ".hf"), "HF_DATASETS_CACHE": str(STAGE / "datasets-cache"),
                       "TMPDIR": str(BUDGET / "tmp"), "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
                       "MKL_NUM_THREADS": "4", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
                admission = {"label": label, "gpu": gpu, "cap_mib": cap, "free_before_mib": free,
                             "shared": shared, "time": time.strftime("%F %T")}
                if shared:
                    admission["native_bridge_reference_peak_allocated_mib"] = read(BRIDGE / "isolated-w8a8/intervention-done.json")["peak_allocated_mib"]
                with (STAGE / "resource-admissions.jsonl").open("a") as record:
                    record.write(json.dumps(admission) + "\n")
                print(json.dumps(admission), flush=True)
                with (STAGE / f"{label}.log").open("x") as log:
                    process = subprocess.Popen([sys.executable, str(STAGE / "rtn_group64.py"), *command,
                                                "--gpu-cap-mib", str(cap)], cwd=STAGE, env=env,
                                               stdout=log, stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        if shared:
                            remaining = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
                                                                    "--format=csv,noheader,nounits"], text=True).strip())
                            if remaining < 1536:
                                process.terminate()
                                break
                        time.sleep(3)
                    status = process.wait()
                if status:
                    raise RuntimeError(f"Preserved incomplete {label}; inspect before recovery")
                return
        save(STAGE / "status.json", {"pending": label, "phase": "waiting for GPU memory", "time": time.strftime("%F %T")})
        time.sleep(10)


def main():
    controller = (STAGE / "controller.lock").open("a")
    fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = STAGE.parent / "masquant-replication128-20261201/plan.json"
    assets = STAGE / "rtn-assets/manifest.json"
    assert read(assets)["cmc_bf16_bytes"] == 0
    registration = {"scope": "Exploratory matched group64 RTN controls on the existing 128 development images",
                    "arms": ["w4a16", "contiguous64", "modal64"], "weight_quantization": "Same author symmetric W4 per-output-channel in all arms",
                    "learned_smoothing": False, "cmc_bf16_bytes": 0, "eos_bias": 0, "max_new_tokens": 128,
                    "A4_dynamic_scales_per_token": 13104, "A16_dynamic_scales_per_token": 0,
                    "source_sha256": {str(path): sha(path) for path in
                                      (plan, assets, STAGE / "rtn_group64.py", STAGE / "eval_budget.py", STAGE / "prepare_matching_order.py")}}
    if (STAGE / "registered.json").exists():
        assert read(STAGE / "registered.json") == registration
    else:
        save(STAGE / "registered.json", registration)
    for arm in registration["arms"]:
        if arm == "modal64" and not (STAGE / "ordering-done.json").exists():
            launch("ordering", ["collect", "--work", str(STAGE), "--trace-manifest", str(BUDGET / "fit-population/widths.json")])
        if (STAGE / arm / "done.json").exists():
            continue
        if (STAGE / arm).exists():
            raise RuntimeError(f"Incomplete {arm}; inspect before recovery")
        launch(arm, ["eval", "--work", str(STAGE), "--arm", arm, "--plan", str(plan), "--output", str(STAGE / arm)])
    sys.path.insert(0, str(BUDGET))
    import numpy as np
    from audit_budget_pilot import paired, read_jsonl

    frozen = read(plan)
    vectors = {}
    for arm in registration["arms"]:
        path = STAGE / arm
        done = read(path / "done.json")
        assert done["method"] == "RTN" and done["cmc_bf16_bytes"] == 0 and done["rank_ratio"] == 0
        assert done["scales_per_token"] == (0 if arm == "w4a16" else 13104)
        assert read(path / "evaluation-plan.json") == frozen and not read_jsonl(path / "failures.jsonl")
        records = read_jsonl(path / "per_question_scores.jsonl")
        assert [row["question_id"] for row in records] == frozen["question_ids"]
        assert [row["original_doc_id"] for row in records] == frozen["original_doc_ids"]
        vectors[arm] = np.array([row["score"] for row in records])
        assert np.isclose(vectors[arm].mean(), read(path / "summary.json")["results"]["textvqa_val"]["exact_match,none"])
    images, group = np.unique(frozen["image_ids"], return_inverse=True)
    result = {"scope": registration["scope"], "n": 128, "images": len(images),
              "scores": {name: float(values.mean() * 100) for name, values in vectors.items()},
              "modal_minus_contiguous": paired(vectors["modal64"], vectors["contiguous64"], group, len(images)),
              "cmc_bytes_each": 0, "A4_dynamic_scales_each": 13104}
    save(STAGE / "rtn-paired.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
