"""Prepare and audit a matched 7B CMC transfer pilot on frozen development images."""

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 2**20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def admission(gpu, shared_peer_pid=0):
    def query(kind):
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), kind, "--format=csv,noheader,nounits"], text=True).strip()
    pids = set(query("--query-compute-apps=pid").splitlines()) - {""}
    free = int(query("--query-gpu=memory.free"))
    if not pids and free >= 22500:
        return {"cap_mib": 22000, "peer_pids": [], "free_mib": free}
    # A bounded lease may coexist with the explicitly recorded existing process.
    # Never terminate, renice, or otherwise modify the peer.
    if gpu == 3 and shared_peer_pid and pids == {str(shared_peer_pid)} and free >= 21500:
        return {"cap_mib": 19500, "peer_pids": sorted(pids), "free_mib": free}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--shared-gpu3-peer-pid", type=int, default=0)
    args = parser.parse_args()
    work = args.work.resolve()
    stage = work / "transfer-pilot"
    stage.mkdir(exist_ok=True)
    locks = work.parent / "masquant-full-groups-20261201"
    project = Path.home() / "masquant-repro"
    plan = work.parent / "masquant-replication128-20261201/plan.json"
    controller = (stage / "controller.lock").open("a")
    fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
    environment = {**os.environ, "HF_HOME": str(project / ".hf"), "HF_HUB_OFFLINE": "1",
                   "TMPDIR": str(work / "tmp"), "HF_DATASETS_CACHE": str(work / "datasets-cache"),
                   "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    (work / "tmp").mkdir(exist_ok=True)
    while not all((work / name).is_file() for name in
                  ("mapping.pt", "cmc.pt", "traces/capture.json", "traces/sample-127.pt")):
        write(stage / "status.json", {"phase": "waiting for model-specific 7B CMC, orderings and 128 traces",
                                      "updated": time.strftime("%F %T")})
        time.sleep(30)
    import torch
    from qwen_vl_layout import projection_shapes, scale_counts

    scales, = work.glob("training/**/mas_parameters.pth")
    capture = read(work / "traces/capture.json")
    geometry = projection_shapes(capture["model_config"])
    assert len(geometry) == 196 and scale_counts(geometry)[64] == 17696
    assert all((work / f"traces/sample-{index:03}.pt").is_file() for index in range(128))
    mapping = torch.load(work / "mapping.pt", map_location="cpu", weights_only=True)
    assert set(mapping["mappings"]) == set(geometry)
    scale_hash = digest(scales)
    assert mapping["metadata"]["scale_sha256"] == scale_hash
    assert mapping["metadata"]["cmc"] == str(work / "cmc.pt")
    fit = work / "fit-population/widths.json"
    fit.parent.mkdir(exist_ok=True)
    manifest = {"trace_config": capture, "scale_sha256": scale_hash,
                "mapping_sha256": digest(work / "mapping.pt"), "scale_budget": 17696, "methods": {},
                "scope": "Manifest only for constant group64; no group-width allocation is used"}
    if fit.exists():
        assert read(fit) == manifest
    else:
        write(fit, manifest)
    registered = {"scope": "Exploratory 7B transfer pilot on the existing 128-image development plan",
                  "model": capture["model"], "cmc_bf16_bytes_each": 610025472,
                  "dynamic_scales_per_token_each": 17696, "arms": ["uniform", "fitted", "shuffled"],
                  "shuffle_seed": 20261202, "group_width": 64, "floating_dtype": "bfloat16",
                  "quantization": "W4A4 simulation, frozen author A8 smoothing, separate modality ordering",
                  "plan_sha256": digest(plan), "scales_sha256": scale_hash,
                  "mapping_sha256": manifest["mapping_sha256"], "cmc_sha256": digest(work / "cmc.pt"),
                  "generation_max_new_tokens": 128, "eos_bias": 0,
                  "comparisons": ["fitted minus uniform", "fitted minus shuffled", "shuffled minus uniform"]}
    registration = stage / "registered.json"
    if registration.exists():
        assert read(registration) == registered
    else:
        write(registration, registered)
    rank_file = work / "rank-map.json"
    rank_process = rank_log = None
    if not rank_file.exists():
        rank_log = (stage / "fit-ranks.log").open("x")
        rank_process = subprocess.Popen(
            [sys.executable, str(work / "fit_cmc_budget.py"), "--traces", str(work / "traces"),
             "--mapping", str(work / "mapping.pt"), "--scales", str(scales), "--cmc", str(work / "cmc.pt"),
             "--output", str(rank_file)], cwd=work, env=environment, stdout=rank_log, stderr=subprocess.STDOUT)
    active = {}
    shuffled = work / "family-shuffled-rank-map.json"
    while True:
        if rank_process is not None and rank_process.poll() is not None:
            if rank_process.returncode:
                raise RuntimeError("7B CPU rank fitting failed; see fit-ranks.log")
            rank_log.close()
            rank_process = None
        if rank_file.exists() and not shuffled.exists():
            allocation = read(rank_file)
            assert allocation["budget_bf16_bytes"] == 610025472
            assert allocation["projection_count"] == 168
            groups = defaultdict(list)
            for name in sorted(allocation["rank_map"]):
                groups[(name.rsplit(".", 1)[-1], geometry[name])].append(name)
            generator = random.Random(20261202)
            replacement = {}
            for names in groups.values():
                ranks = [allocation["rank_map"][name] for name in names]
                generator.shuffle(ranks)
                replacement.update(zip(names, ranks))
            original_bytes = sum(2 * sum(geometry[name]) * rank for name, rank in allocation["rank_map"].items())
            shuffled_bytes = sum(2 * sum(geometry[name]) * rank for name, rank in replacement.items())
            assert original_bytes == shuffled_bytes == 610025472
            write(shuffled, {**allocation, "rank_map": replacement,
                             "strategy": "Within-family-and-shape rank permutation; fitted histograms preserved",
                             "shuffle_seed": 20261202, "fitted_source_sha256": digest(rank_file)})
        for name, (process, device, log, gpu, allocation) in list(active.items()):
            if process.poll() is None and allocation["peer_pids"]:
                free = int(subprocess.check_output(
                    ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
                     "--format=csv,noheader,nounits"], text=True).strip())
                if free < 1536:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    write(stage / f"{name}-resource-stop.json",
                          {"free_mib": free, "reason": "shared GPU reserve fell below 1536 MiB",
                           "terminated_pid": process.pid, "peer_pids_untouched": allocation["peer_pids"]})
            if process.poll() is not None:
                log.close()
                device.close()
                del active[name]
                if process.returncode:
                    raise RuntimeError(f"7B {name} failed; preserve output and inspect {name}.log")
        pending = [name for name in registered["arms"] if name not in active and not (stage / name / "done.json").exists()
                   and (name == "uniform" or (rank_file.exists() and shuffled.exists()))]
        for name in pending:
            if (stage / name).exists():
                raise RuntimeError(f"Incomplete {name} output exists; inspect before recovery")
            for gpu in (0, 3, 2, 1):
                device = (locks / f"gpu-{gpu}.lock").open("a")
                try:
                    fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    allocation = admission(gpu, args.shared_gpu3_peer_pid)
                except BlockingIOError:
                    allocation = None
                if allocation is None:
                    device.close()
                    continue
                command = [sys.executable, str(work / "eval_budget.py"), "--work", str(work),
                           "--fit-dir", "fit-population", "--method", "group64-modal", "--rank", ".05",
                           "--mapping", str(work / "mapping.pt"), "--scales", str(scales), "--cmc", str(work / "cmc.pt"),
                           "--dataset", "textvqa", "--plan", str(plan), "--output", str(stage / name),
                           "--gpu-cap-mib", str(allocation["cap_mib"]), "--verify"]
                if name != "uniform":
                    command += ["--rank-map", str(rank_file if name == "fitted" else shuffled)]
                log = (stage / f"{name}.log").open("x")
                env = {**environment, "CUDA_VISIBLE_DEVICES": str(gpu)}
                process = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
                active[name] = process, device, log, gpu, allocation
                with (stage / "resource-admissions.jsonl").open("a") as record:
                    record.write(json.dumps({"time": time.strftime("%F %T"), "arm": name,
                                             "gpu": gpu, "pid": process.pid, **allocation}) + "\n")
                print(time.strftime("%F %T"), "7B", name, "pilot GPU", gpu, "PID", process.pid, flush=True)
                break
        done = [name for name in registered["arms"] if (stage / name / "done.json").is_file()]
        write(stage / "status.json", {"phase": "pilots and CPU rank fitting", "updated": time.strftime("%F %T"),
                                      "completed": done, "rank_fit_ready": rank_file.exists(),
                                      "active": {name: {"pid": item[0].pid, "gpu": item[3]} for name, item in active.items()}})
        if len(done) == 3 and not active:
            break
        time.sleep(5)
    import numpy as np
    from audit_budget_pilot import paired

    expected = read(plan)
    images, grouping = np.unique(expected["image_ids"], return_inverse=True)
    assert len(images) == 128
    scores, protocols, holdouts = {}, {}, {}
    for name in registered["arms"]:
        folder = stage / name
        metadata = read(folder / "done.json")
        assert metadata["cmc_bf16_bytes"] == 610025472
        assert metadata["scales_per_token"] == 17696
        assert metadata["failures"] == 0 and metadata["smoke"]["image_text"]["projections"] == 196
        assert read(folder / "evaluation-plan.json") == expected
        holdouts[name] = read(folder / "holdout_manifest.json")
        assert not rows(folder / "failures.jsonl")
        outcomes = rows(folder / "per_question_scores.jsonl")
        assert [row["original_doc_id"] for row in outcomes] == expected["original_doc_ids"]
        assert [row["question_id"] for row in outcomes] == expected["question_ids"]
        scores[name] = np.array([row["score"] for row in outcomes])
        official = read(folder / "summary.json")["results"]["textvqa_val"]["exact_match,none"]
        assert np.isclose(scores[name].mean(), official)
        protocols[name] = {key: metadata[key] for key in
                           ("method", "dataset", "mode", "scales_per_token", "width_map_sha256", "smoothing_sha256",
                            "mapping_sha256", "cmc", "rank_ratio", "cmc_bf16_bytes", "dtype", "eos_bias", "max_new_tokens")}
    assert protocols["uniform"] == protocols["fitted"] == protocols["shuffled"]
    assert holdouts["uniform"] == holdouts["fitted"] == holdouts["shuffled"]
    comparisons = {f"{a} minus {b}": paired(scores[a], scores[b], grouping, len(images))
                   for a, b in (("fitted", "uniform"), ("fitted", "shuffled"), ("shuffled", "uniform"))}
    report = {"scope": registered["scope"], "questions": 128, "images": 128,
              "scores": {name: float(value.mean() * 100) for name, value in scores.items()},
              "paired": comparisons, "matched_protocol": protocols["uniform"],
              "notes": "Pilot results guide subsequent transfer checks; this is an existing development cohort."}
    write(stage / "paired.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
