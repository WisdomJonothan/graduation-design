"""Evaluate the separately trained equal-loss checkpoint under the frozen A4 protocol."""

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
EQUAL = STAGE.parent / "masquant-w4a8-eq-20261201"
PROJECT = Path.home() / "masquant-repro"
sys.path.insert(0, str(STAGE.parent / "masquant-splitq-bridge-20261203"))
from queue_splitq_isolation import short_spectral_only


def read(path):
    return json.loads(path.read_text())


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def launch(label, command):
    while True:
        lanes = [(1, "gpu-1-extra.lock", True)] + [(gpu, f"gpu-{gpu}.lock", False) for gpu in (1, 3, 2, 0)]
        for gpu, lock, shared in lanes:
            with (STAGE.parent / "masquant-full-groups-20261201" / lock).open("a") as device:
                try:
                    fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if shared and not short_spectral_only(gpu):
                    continue
                free = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                           "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                if free < 13500:
                    continue
                cap = min(11500 if shared else 17000, free - 1450)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
                       "HF_HOME": str(PROJECT / ".hf"), "HF_DATASETS_CACHE": str(STAGE / "datasets-cache"),
                       "TMPDIR": str(BUDGET / "tmp"), "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
                       "MKL_NUM_THREADS": "4", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
                print(time.strftime("%F %T"), label, "GPU", gpu, "cap", cap, "shared", shared, flush=True)
                with (STAGE / f"{label}.log").open("x") as log:
                    process = subprocess.Popen([sys.executable, *command, "--gpu-cap-mib", str(cap)],
                                               cwd=STAGE, env=env, stdout=log, stderr=subprocess.STDOUT)
                    while shared and process.poll() is None:
                        remaining = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                                        "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                        if remaining < 1200:
                            process.terminate()
                            break
                        time.sleep(3)
                    result = process.wait()
                if result:
                    raise RuntimeError(f"{label} failed; inspect the preserved log and outputs")
                return
        save(STAGE / "status.json", {"phase": "waiting for GPU", "pending": label, "updated": time.strftime("%F %T")})
        time.sleep(10)


def main():
    controller = (STAGE / "controller.lock").open("a")
    fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scales, = EQUAL.glob("training/**/mas_parameters.pth")
    assert digest(scales) == "09b85d564a86b3449f0c446094f7d856524a41a03253d0390ae55f13ea0e4832"
    cmc = EQUAL / "cmc.pt"
    cache = PROJECT / "author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
    model = PROJECT / "models/Qwen2.5-VL-3B-Instruct"
    plan = STAGE.parent / "masquant-replication128-20261201/plan.json"
    registration = {"scope": "Exploratory loss-coefficient by CMC-size control; distinct from the default author-code calibration",
                    "training_intervention": read(EQUAL / "config_verified.json")["intervention"],
                    "inference": {"weight_bits": 4, "activation_bits": 4, "group_width": 64,
                                  "separate_modality_ordering": True, "eos_bias": 0, "max_new_tokens": 128},
                    "uniform_cmc_ranks": [0.2, 0.05], "source_sha256": {str(path): digest(path) for path in
                      (scales, cmc, plan, STAGE / "prepare_matching_order.py", STAGE / "eval_budget.py")}}
    if (STAGE / "registered.json").exists():
        assert read(STAGE / "registered.json") == registration
    else:
        save(STAGE / "registered.json", registration)
    if not (STAGE / "ordering-done.json").exists():
        command = [str(STAGE / "prepare_matching_order.py"), "--root", str(PROJECT), "--work", str(STAGE),
                   "--model", str(model), "--scales", str(scales), "--cmc", str(cmc), "--cache", str(cache),
                   "--trace-manifest", str(BUDGET / "fit-population/widths.json")]
        launch("ordering", command)
    for rank, label in ((.2, "equal-rank02"), (.05, "equal-rank005")):
        if (STAGE / label / "done.json").exists():
            continue
        if (STAGE / label).exists():
            raise RuntimeError(f"Inspect incomplete {label} before recovery")
        command = [str(STAGE / "eval_budget.py"), "--work", str(STAGE), "--fit-dir", "fit-population",
                   "--method", "group64-modal", "--rank", str(rank), "--scales", str(scales), "--cmc", str(cmc),
                   "--mapping", str(STAGE / "mapping.pt"), "--dataset", "textvqa", "--plan", str(plan),
                   "--output", str(STAGE / label), "--fast-decode", "--verify"]
        launch(label, command)
    sys.path.insert(0, str(BUDGET))
    import numpy as np
    from audit_budget_pilot import paired, read_jsonl

    expected = read(plan)
    by_question = {}
    for part in range(4):
        folder = STAGE.parent / "masquant-full-groups-20261201" / f"calA8-modal-text-part{part}.try1"
        for row in read(folder / "samples.json")["textvqa_val"]:
            by_question[row["doc"]["question_id"]] = row["exact_match"]
    default02 = np.array([by_question[qid] for qid in expected["question_ids"]])
    default05_path = BUDGET / "group64-modal-rank.05-128"
    assert read(default05_path / "evaluation-plan.json") == expected
    default05 = np.array([row["score"] for row in read_jsonl(default05_path / "per_question_scores.jsonl")])
    scores = {"default-rank02": default02, "default-rank005": default05}
    for label, byte_count in (("equal-rank02", 1027104768), ("equal-rank005", 262545408)):
        folder = STAGE / label
        done = read(folder / "done.json")
        assert done["cmc_bf16_bytes"] == byte_count and done["scales_per_token"] == 13104
        assert done["smoothing_sha256"] == digest(scales) and done["failures"] == 0
        assert read(folder / "evaluation-plan.json") == expected and not read_jsonl(folder / "failures.jsonl")
        rows = read_jsonl(folder / "per_question_scores.jsonl")
        assert [row["question_id"] for row in rows] == expected["question_ids"]
        scores[label] = np.array([row["score"] for row in rows])
        assert np.isclose(scores[label].mean(), read(folder / "summary.json")["results"]["textvqa_val"]["exact_match,none"])
    images, groups = np.unique(expected["image_ids"], return_inverse=True)
    report = {"scope": registration["scope"], "questions": 128,
              "scores": {name: float(values.mean() * 100) for name, values in scores.items()},
              "paired": {rank: paired(scores["equal-" + rank], scores["default-" + rank], groups, len(images))
                         for rank in ("rank02", "rank005")},
              "comparison": "Each loss version uses its own matching smoothing, CMC mother and newly collected ordering"}
    save(STAGE / "equal-a4-paired.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
