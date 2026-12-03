"""Queue a matched four-arm precision intervention, gated by the native endpoint."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
SOURCE = Path("/homeB/wujiaheng/masquant-splitq-stage-20261202")
PROJECT = Path.home() / "masquant-repro"
ARMS = {"isolated-w8a8": (8, 8), "isolated-w4a8": (4, 8),
        "isolated-w8a4": (8, 4), "isolated-w4a4": (4, 4)}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2) + "\n")
    partial.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_endpoint(plan):
    reference = read(SOURCE / "author-eval-parallel/samples_textvqa_val.json")
    reference = {row["doc_id"]: row for row in reference}
    samples = sorted(read(ROOT / "isolated-w8a8/samples_textvqa_val.json"), key=lambda row: row["doc_id"])
    assert len(samples) == len(plan["original_doc_ids"]) == 128
    for index, row in zip(plan["original_doc_ids"], samples):
        previous = reference[index]
        assert row["doc"] == previous["doc"]
        assert row["resps"] == previous["resps"] and row["exact_match"] == previous["exact_match"]
    save(ROOT / "native-endpoint-check.json", {"questions": 128, "all_raw_responses_exact": True,
                                                "official_scores_exact": True, "documents_exact": True})


def short_spectral_only(gpu):
    """Admit a second job only alongside our own capped, short-image shard."""
    output = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                                      "--format=csv,noheader,nounits"], text=True).strip()
    if not output or len(output.splitlines()) != 1:
        return False
    process = Path("/proc") / output
    try:
        command = (process / "cmdline").read_bytes().split(b"\x00")
        own = process.stat().st_uid == os.getuid()
    except FileNotFoundError:
        return False
    cap = command.index(b"--gpu-cap-mib") if b"--gpu-cap-mib" in command else -1
    return (own and cap >= 0 and command[cap + 1] == b"10100"
            and any(b"spectral-full-stage/eval_budget.py" in argument for argument in command)
            and any(argument.endswith((b"spectral-full-text-part2", b"spectral-full-text-part3")) for argument in command))


def main():
    controller = (ROOT / "controller.lock").open("a")
    fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_plan = ROOT / "independent-plan.json"
    original = read(source_plan)
    plan = dict(original)
    plan["scope"] = "Independent 128-image isolated-branch precision confirmation, excludes all original development images"
    plan["source_plan_sha256"] = sha(source_plan)
    if (ROOT / "plan.json").exists():
        assert read(ROOT / "plan.json") == plan
    else:
        save(ROOT / "plan.json", plan)
    registration = {"scope": plan["scope"], "arms": ARMS, "source_checkpoint_sha256":
                    read(SOURCE / "author-default-w4a4/manifest.json")["checkpoint"]["sha256"],
                    "held_fixed": ["Learned transforms", "Isolation masks", "Learned clipping", "CWS", "MAC", "Native input and generation protocol"],
                    "quantization_rule": "Restore original unfused weights independently before each arm; change isolated precision before fusion",
                    "native_endpoint_gate": "W8A8 responses and scores must match completed native full evaluation",
                    "source_sha256": {name: sha(ROOT / name) for name in
                                      ("plan.json", "splitq_isolation_intervention.py", "eval_splitq_isolation.py", "queue_splitq_isolation.py")}}
    registration = json.loads(json.dumps(registration))
    if (ROOT / "registered.json").exists():
        assert read(ROOT / "registered.json") == registration
    else:
        save(ROOT / "registered.json", registration)
    equal = ROOT.parent / "masquant-equal-a4-20261203/equal-a4-paired.json"
    while not equal.exists():
        save(ROOT / "status.json", {"phase": "waiting for priority equal-loss A4 pilots", "updated": time.strftime("%F %T")})
        time.sleep(2)
    for name, (weight_bits, activation_bits) in ARMS.items():
        while not (ROOT / name / "intervention-done.json").exists():
            if (ROOT / name).exists():
                raise RuntimeError(f"Incomplete {name}; inspect before recovery")
            ran = False
            lanes = [(gpu, f"gpu-{gpu}.lock", False) for gpu in (3, 2, 1, 0)]
            lanes.append((1, "gpu-1-extra.lock", True))
            for gpu, lock, shared in lanes:
                with (ROOT.parent / "masquant-full-groups-20261201" / lock).open("a") as device:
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
                    cap = min(11500 if shared else 18500, free - 1450)
                    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
                           "HF_DATASETS_OFFLINE": "1", "HF_HOME": str(PROJECT / ".hf"),
                           "HF_DATASETS_CACHE": str(SOURCE / "task-snapshots"), "TMPDIR": str(SOURCE / "tmp"),
                           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1",
                           "PYTHONPATH": f"{ROOT}:{SOURCE}/SplitQ/src:{SOURCE}/lmms-9c030a5",
                           "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
                    command = [sys.executable, str(ROOT / "eval_splitq_isolation.py"), "--weight-bits", str(weight_bits),
                               "--activation-bits", str(activation_bits), "--plan", str(ROOT / "plan.json"),
                               "--output", str(ROOT / name), "--cap-mib", str(cap)]
                    print(time.strftime("%F %T"), name, "GPU", gpu, "cap", cap, "shared", shared, flush=True)
                    with (ROOT / f"{name}.log").open("x") as log:
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                        while shared and process.poll() is None:
                            remaining = int(subprocess.check_output(["nvidia-smi", "-i", str(gpu),
                                            "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                            if remaining < 1200:
                                process.terminate()
                                break
                            time.sleep(3)
                        status = process.wait()
                    if status:
                        raise RuntimeError(f"{name} failed; see log")
                    ran = True
                    break
            if not ran:
                save(ROOT / "status.json", {"updated": time.strftime("%F %T"), "phase": "waiting for GPU capacity", "pending": name})
                time.sleep(15)
        if name == "isolated-w8a8":
            native_endpoint(plan)
    sys.path.insert(0, str(ROOT.parent / "masquant-budget-20261202"))
    import numpy as np
    from audit_budget_pilot import paired

    fusion, traces, scores, settings = {}, {}, {}, {}
    for name in ARMS:
        output = ROOT / name
        fusion[name] = read(output / "fusion-audit.json")["projections"]
        assert len(fusion[name]) == 252 and not rows(output / "failures.jsonl")
        traces[name] = sorted(rows(output / "token_trace.jsonl"), key=lambda row: row["doc_id"])
        samples = sorted(read(output / "samples_textvqa_val.json"), key=lambda row: row["doc_id"])
        scores[name] = np.array([row["exact_match"] for row in samples])
        settings[name] = read(output / "intervention-done.json")
        assert np.isclose(scores[name].mean(), read(output / "metrics.json")["results"]["textvqa_val"]["exact_match,none"])
        for base, current in zip(fusion["isolated-w8a8"], fusion[name]):
            for key in ("module", "base_unfused_weight_sha256", "main_fused_weight_sha256", "isolated_mask_sha256",
                        "main_parameters", "isolated_parameters", "cws_mac_sha256"):
                assert current[key] == base[key], (name, key)
        for base, current in zip(traces["isolated-w8a8"], traces[name]):
            assert current["inputs"] == base["inputs"] and current["generation"] == base["generation"]
    for a, b in (("isolated-w8a8", "isolated-w8a4"), ("isolated-w4a8", "isolated-w4a4")):
        assert [row["isolated_fused_weight_sha256"] for row in fusion[a]] == [row["isolated_fused_weight_sha256"] for row in fusion[b]]
    images, groups = np.unique(plan["image_ids"], return_inverse=True)
    report = {"scope": plan["scope"], "questions": 128, "images": len(images),
              "scores": {name: float(value.mean() * 100) for name, value in scores.items()},
              "versus_native": {name: paired(value, scores["isolated-w8a8"], groups, len(images))
                                for name, value in scores.items() if name != "isolated-w8a8"},
              "native_endpoint_exact": True, "main_and_auxiliary_weights_exact_across_arms": True,
              "input_tensors_and_generation_exact_across_arms": True,
              "effective_decoder_weight_bits": {name: settings[name]["effective_decoder_weight_bits"] for name in ARMS},
              "notes": "Diagnostic of a frozen trained checkpoint; original floating CWS/MAC remain in every arm."}
    save(ROOT / "isolation-paired.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
