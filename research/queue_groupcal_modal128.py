"""Collect the trained A4 channel order once, evaluate two ranks, then audit the matched pilots."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


STAGE = Path("/homeB/wujiaheng/masquant-groupcal-modal-20261203")
ARMS = {"pilot-r02": (0.2, 1027104768), "pilot-r005": (0.05, 262545408)}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def try_lock(handle):
    import fcntl

    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def gpu_read(gpu, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), query, "--format=csv,noheader,nounits"], text=True
    ).strip()


def registration(stage, training, project):
    project_env = project / ".venv-fa312/bin/python"
    require(
        stage.name == STAGE.name
        and training.name == "masquant-train-group64-20261203"
        and stage.parent == training.parent
        and project_env.is_file(),
        "Require the independent server stages and Python",
    )
    tr = training / "full-done.json"
    cm = training / "contiguous64-cmc-done.json"
    full, bank = read(tr), read(cm)
    require(
        full["verified"] is bank["verified"] is True
        and full["actual_adamw_steps"] == full["attempted_steps"] == 9216
        and full["registration_sha256"] == bank["training_registration_sha256"]
        and full["checkpoint_sha256"] == bank["scales_sha256"]
        and bank["training_done_sha256"] == sha(tr)
        and bank["mother_rank_ratio"] == 0.2,
        "Expected matching verified grouped A4 training and fresh CMC",
    )
    plan = stage.parent / "masquant-replication128-20261201/plan.json"
    plan_sha = sha(plan)
    require(
        plan_sha == "acdf31416f8793f27d305423e211731d96bb9c0daabb645f2b76f7f0f38e717a",
        "Unexpected pilot plan",
    )
    scripts = [
        stage / name
        for name in (
            "queue_groupcal_modal128.py",
            "groupcal_modal128.py",
            "audit_groupcal_modal128.py",
            "audit_splitq128_matched.py",
        )
    ]
    return {
        "training_stage": str(training),
        "project": str(project),
        "python": str(project_env),
        "plan_sha256": plan_sha,
        "cmc_sha256": bank["cmc_sha256"],
        "smoothing_sha256": bank["scales_sha256"],
        "full_marker_sha256": sha(tr),
        "cmc_marker_sha256": sha(cm),
        "source_sha256": {str(f): sha(f) for f in scripts},
        "arms": {k: {"rank_ratio": v[0], "cmc_bf16_bytes": v[1]} for k, v in ARMS.items()},
        "gpu_policy": "One process per clear GPU with a primary lease; no automatic retries.",
    }


def marker(stage, name):
    return stage / "modal-order-done.json" if name == "order" else stage / name / "modal-eval-done.json"


def verified(stage, name, reg):
    path = marker(stage, name)
    if not path.exists():
        return False
    record = read(path)
    require(
        record["verified"] is True and record["smoothing_sha256"] == reg["smoothing_sha256"],
        f"{name} scale mismatch",
    )
    if name == "order":
        require(
            record["cmc_sha256"] == reg["cmc_sha256"] and len(record["mapping_sha256"]) == 64,
            "Unmatched ordering",
        )
    else:
        ratio, nbytes = ARMS[name]
        order = read(marker(stage, "order"))
        require(
            record["mapping_sha256"] == order["mapping_sha256"]
            and record["rank_ratio"] == ratio
            and record["cmc_bf16_bytes"] == nbytes
            and record["questions"] == 128
            and record["failures"] == 0
            and record["scales_per_token"] == 13104,
            f"Invalid completion for {name}",
        )
    return True


def job_state(stage, name, reg):
    work = stage / "queue-runs" / name
    if (work / "exit.json").exists():
        outcome = read(work / "exit.json")
        if outcome["returncode"] != 0 or not outcome["verified"]:
            return "blocked"
        require(verified(stage, name, reg), f"Verified marker removed for {name}")
        return "done"
    if work.exists():
        # Children retain the controller lock. At restart a missing exit code requires review.
        return "blocked"
    if verified(stage, name, reg):
        return "done"
    if name == "order" and (stage / "ordering").exists():
        return "external"
    leftovers = (
        [stage / name]
        if name != "order"
        else [stage / k for k in ("ordering", "mapping.pt", "ordering-done.json", "fit-population")]
    )
    return "blocked" if any(p.exists() for p in leftovers) else "pending"


def acquire(locks, gpu, cap):
    lease = (locks / f"gpu-{gpu}.lock").open("a")
    admitted = False
    try:
        if not try_lock(lease) or gpu_read(gpu, "--query-compute-apps=pid"):
            return None
        free = int(gpu_read(gpu, "--query-gpu=memory.free"))
        if free < cap + 1536:
            return None
        admitted = True
        return lease, free
    finally:
        if not admitted:
            lease.close()


def launch(stage, training, project, name, gpu, free, cap, controller, lease):
    folder = stage / "queue-runs" / name
    folder.mkdir(exist_ok=False)
    cmd = [
        str(project / ".venv-fa312/bin/python"),
        "-u",
        str(stage / "groupcal_modal128.py"),
        "order" if name == "order" else "eval",
        "--stage",
        str(stage),
        "--training-stage",
        str(training),
        "--root",
        str(project),
        "--gpu-cap-mib",
        str(cap),
    ]
    if name != "order":
        cmd.extend(["--rank", str(ARMS[name][0]), "--output", str(stage / name)])
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HOME": str(project / ".hf"),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TMPDIR": str(stage / "tmp"),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    info = {
        "command": cmd,
        "gpu": gpu,
        "free_mib_at_admission": free,
        "gpu_cap_mib": cap,
        "start_unix": time.time(),
    }
    save(folder / "start.json", info)
    try:
        with (folder / "process.log").open("x") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=stage,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(controller.fileno(), lease.fileno()),
            )
    except OSError as exc:
        save(
            folder / "exit.json",
            {"returncode": None, "verified": False, "detail": str(exc), "end_unix": time.time()},
        )
        return None
    save(folder / "start.json", {**info, "pid": proc.pid})
    return proc


def run_jobs(stage, training, project, devices, cap, reg, controller):
    for name in ("queue-runs", "tmp"):
        (stage / name).mkdir(exist_ok=True)
    locks = stage.parent / "masquant-full-groups-20261201"
    jobs = {}
    try:
        while True:
            for gpu, (name, process, lease) in list(jobs.items()):
                code = process.poll()
                if code is None:
                    continue
                try:
                    good = code == 0 and verified(stage, name, reg)
                    detail = None
                except (KeyError, ValueError, OSError) as exc:
                    good, detail = False, str(exc)
                save(
                    stage / "queue-runs" / name / "exit.json",
                    {"returncode": code, "verified": good, "detail": detail, "end_unix": time.time()},
                )
                lease.close()
                del jobs[gpu]
            running = {args[0] for args in jobs.values()}
            names = ("order", *ARMS)
            states = {
                name: ("active" if name in running else job_state(stage, name, reg)) for name in names
            }
            if states["order"] == "blocked":
                raise RuntimeError("Ordering needs review; both pilot arms remain gated")
            if states["order"] == "external":
                save(
                    stage / "modal-queue-status.json",
                    {
                        "phase": "waiting for a separately started ordering or operator review",
                        "expected": str(marker(stage, "order")),
                        "updated_unix": time.time(),
                    },
                )
                time.sleep(20)
                continue
            ready = [
                n
                for n in names
                if states[n] == "pending" and (n == "order" or states["order"] == "done")
            ]
            if not ready and not jobs:
                blocked = [n for n, s in states.items() if s != "done"]
                require(not blocked, f"Incomplete attempts preserved for review: {blocked}")
                return
            for gpu in devices:
                if gpu in jobs or not ready:
                    continue
                resources = acquire(locks, gpu, cap)
                if resources is None:
                    continue
                lease, free = resources
                name = ready.pop(0)
                try:
                    proc = launch(stage, training, project, name, gpu, free, cap, controller, lease)
                except BaseException:
                    lease.close()
                    raise
                if proc is None:
                    lease.close()
                    states[name] = "blocked"
                else:
                    jobs[gpu] = (name, proc, lease)
                    states[name] = "active"
            save(
                stage / "modal-queue-status.json",
                {
                    "states": states,
                    "gpu_jobs": {str(g): [n, p.pid] for g, (n, p, _) in jobs.items()},
                    "updated_unix": time.time(),
                },
            )
            time.sleep(5 if jobs else 20)
    finally:
        for _, _, lease in jobs.values():
            lease.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=STAGE)
    p.add_argument(
        "--training-stage", type=Path, default=STAGE.parent / "masquant-train-group64-20261203"
    )
    p.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    p.add_argument("--gpus", nargs="+", choices=range(4), type=int, default=[2, 1, 0, 3])
    p.add_argument("--gpu-cap-mib", type=int, default=12800)
    args = p.parse_args()
    require(
        len(set(args.gpus)) == len(args.gpus) and args.gpu_cap_mib > 0,
        "Duplicate GPUs or invalid memory cap",
    )
    stage, training, project = (x.resolve() for x in (args.stage, args.training_stage, args.root))
    with (stage / "modal-controller.lock").open("a") as controller:
        require(try_lock(controller), "A controller or its worker already holds the queue")
        registered = registration(stage, training, project)
        manifest = stage / "modal-queue-registration.json"
        if manifest.exists():
            require(read(manifest) == registered, "Sources or inputs changed after registration")
        else:
            save(manifest, registered)
        try:
            run_jobs(stage, training, project, args.gpus, args.gpu_cap_mib, registered, controller)
            subprocess.run(
                [
                    registered["python"],
                    "-u",
                    str(stage / "audit_groupcal_modal128.py"),
                    "--stage",
                    str(stage),
                    "--training-stage",
                    str(training),
                ],
                cwd=stage,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                check=True,
            )
            save(
                stage / "modal-queue-status.json",
                {"phase": "paired report ready", "report": str(stage / "modal-matched128-paired.json")},
            )
        except Exception as exc:
            save(
                stage / "modal-queue-status.json",
                {"phase": "review required", "detail": str(exc), "updated_unix": time.time()},
            )
            raise


if __name__ == "__main__":
    main()
