"""Freeze and run a small image-precision by CMC-allocation diagnostic."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from audit_budget_pilot import paired, read_jsonl


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    stage = Path(__file__).resolve().parent
    work = stage.parent
    project = Path.home() / "masquant-repro"
    locks = work.parent / "masquant-full-groups-20261201"
    controller = (stage / "controller.lock").open("a")
    fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = stage / "data"
    source = work / "docvqa-stage/data"
    original = read(source / "plan.json")
    subset = {key: value[:16] if isinstance(value, list) and len(value) == 256 else value
              for key, value in original.items()}
    subset.update(scope="First 16 pages in the completed sorting development cohort; exploratory factorial diagnostic",
                  parent_plan_sha256=digest(source / "plan.json"))
    data.mkdir(exist_ok=True)
    if (data / "plan.json").exists():
        assert read(data / "plan.json") == subset
    else:
        pq.write_table(pq.read_table(source / "page-sample.parquet").slice(0, 16), data / "page-sample.parquet")
        save(data / "plan.json", subset)
    ranks = work / "rank-fast-stage/adaptive-rank-replay.json"
    arms = {"uniform-a4": ("uniform", 4), "fitted-a4": ("fitted", 4),
            "uniform-image-a8": ("uniform", 8), "fitted-image-a8": ("fitted", 8)}
    registration = {"scope": subset["scope"], "questions": 16, "cmc_bytes_each": 262545408,
                    "dynamic_scales_per_token_each": 13104, "arms": arms,
                    "image_precision_scope": "216 masked image-prefill branches; all weights W4, text/decode/down A4",
                    "primary_diagnostics": ["Mean answer-content token NLL", "Interaction of precision and CMC allocation"],
                    "generation": {"max_new_tokens": 32, "greedy": True, "eos_bias": 0},
                    "negative_control": "Exact last-token logits across four pure-text smoke decoding steps",
                    "sha256": {str(path.relative_to(work)): digest(path) for path in
                               [data / "plan.json", data / "page-sample.parquet", ranks,
                                stage / "eval_image_precision.py", stage / "eval_budget.py", stage / "docvqa_eval.py"]}}
    # JSON converts tuples to arrays before the equality check on a resumed controller.
    registration = json.loads(json.dumps(registration))
    if (stage / "registered.json").exists():
        assert read(stage / "registered.json") == registration
    else:
        save(stage / "registered.json", registration)
    active = {}
    while True:
        for name, (process, device, log, gpu) in list(active.items()):
            if process.poll() is not None:
                device.close()
                log.close()
                del active[name]
                if process.returncode:
                    for other, held_device, held_log, _ in active.values():
                        if other.poll() is None:
                            other.terminate()
                    for other, held_device, held_log, _ in active.values():
                        other.wait()
                        held_log.close()
                        held_device.close()
                    raise RuntimeError(f"{name} failed; preserve output and inspect its log")
        for name, (strategy, bits) in arms.items():
            if name in active or (stage / name / "done.json").exists():
                continue
            if (stage / name).exists():
                raise RuntimeError(f"Incomplete {name}; inspect before recovery")
            for gpu in (3, 2, 1, 0):
                device = (locks / f"gpu-{gpu}.lock").open("a")
                try:
                    fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    device.close()
                    continue
                free = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                           "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                if free < 19000:
                    device.close()
                    continue
                environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(project / ".hf"),
                               "HF_HUB_OFFLINE": "1", "TMPDIR": str(work / "tmp"),
                               "HF_DATASETS_CACHE": str(stage / "datasets-cache"), "PYTHONUNBUFFERED": "1",
                               "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                               "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
                command = [sys.executable, str(stage / "eval_image_precision.py"), "--image-abits", str(bits),
                           "--work", str(work), "--fit-dir", "fit-population", "--method", "group64-modal",
                           "--rank", ".05", "--dataset", "docvqa", "--docvqa", str(data),
                           "--output", str(stage / name), "--gpu-cap-mib", str(min(20500, free - 1450)),
                           "--fast-decode", "--verify"]
                if strategy == "fitted":
                    command += ["--rank-map", str(ranks)]
                log = (stage / f"{name}.log").open("x")
                process = subprocess.Popen(command, cwd=stage, env=environment, stdout=log, stderr=subprocess.STDOUT)
                active[name] = process, device, log, gpu
                print(time.strftime("%F %T"), name, "GPU", gpu, "PID", process.pid, flush=True)
                break
        completed = [name for name in arms if (stage / name / "done.json").exists()]
        save(stage / "status.json", {"updated": time.strftime("%F %T"), "completed": completed,
                                      "active": {name: {"pid": value[0].pid, "gpu": value[3]} for name, value in active.items()}})
        if len(completed) == 4 and not active:
            break
        time.sleep(20)
    documents, group = np.unique(subset["source_documents"], return_inverse=True)
    vectors, stats, pure_text, protocols, prompt_hashes, lengths = {}, {}, {}, {}, {}, {}
    for name, (_strategy, bits) in arms.items():
        folder = stage / name
        done = read(folder / "done.json")
        assert done["cmc_bf16_bytes"] == 262545408 and done["scales_per_token"] == 13104
        assert done["failures"] == 0 and not read_jsonl(folder / "failures.jsonl")
        assert done["image_branch_activation_bits"] == bits
        assert read(folder / "holdout_manifest.json") == subset
        traces = sorted(read_jsonl(folder / "token_trace.jsonl"), key=lambda row: row["doc_id"])
        samples = sorted(read(folder / "samples.json")["docvqa_val"], key=lambda row: row["doc_id"])
        assert [row["question_id"] for row in traces] == subset["question_ids"]
        assert [row["doc"]["questionId"] for row in samples] == subset["question_ids"]
        prompt_hashes[name] = [row["prompt_sha256"] for row in traces]
        lengths[name] = [row["likelihood"]["length"] for row in traces]
        vectors[name] = np.array([row["likelihood"]["mean_answer_nll"] for row in traces])
        anls = np.array([row["anls"] for row in samples])
        assert np.isfinite(vectors[name]).all()
        assert np.isclose(anls.mean(), read(folder / "summary.json")["results"]["docvqa_val"]["anls,none"])
        stats[name] = {"anls_100": float(anls.mean() * 100), "mean_answer_nll_nats": float(vectors[name].mean())}
        pure_text[name] = done["smoke"]["text_only"]["last_token_logits_sha256"]
        protocols[name] = {key: done[key] for key in
                           ("smoothing_sha256", "mapping_sha256", "cmc", "rank_ratio", "dtype", "eos_bias", "max_new_tokens")}
    for collection in (pure_text, protocols, prompt_hashes, lengths):
        assert all(value == collection["uniform-a4"] for value in collection.values())

    def compare(candidate, control):
        result = paired(candidate, control, group, len(documents))
        return {"difference_nats": result["gain_pp"] / 100,
                "document_bootstrap_95ci_nats": [value / 100 for value in result["image_bootstrap_95ci_pp"]]}

    interaction = (vectors["fitted-a4"] - vectors["uniform-a4"]
                   - vectors["fitted-image-a8"] + vectors["uniform-image-a8"])
    report = {"scope": subset["scope"], "questions": 16, "documents": len(documents), "scores": stats,
              "fitted_minus_uniform_at_image_a4": compare(vectors["fitted-a4"], vectors["uniform-a4"]),
              "fitted_minus_uniform_at_image_a8": compare(vectors["fitted-image-a8"], vectors["uniform-image-a8"]),
              "image_a8_minus_a4_uniform": compare(vectors["uniform-image-a8"], vectors["uniform-a4"]),
              "image_a8_minus_a4_fitted": compare(vectors["fitted-image-a8"], vectors["fitted-a4"]),
              "allocation_by_precision_interaction": compare(interaction, np.zeros_like(interaction)),
              "pure_text_logits_exact_across_all_arms": True,
              "interpretation": "Lower NLL is better; a negative interaction indicates a greater fitted-rank benefit with image A4."}
    save(stage / "factorial-paired.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
