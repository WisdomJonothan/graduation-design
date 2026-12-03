"""Hand off two short comparisons after the ongoing strict GPU work."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from group_worker import claim, idle, pilot, project, python, root


def run(gpu, prior_pid):
    science = root.parent / "masquant-scienceqa-20261201"
    jobs = [
        ("text-shared128", pilot / "text-shared",
         [project / "group_ablation_eval.py", "--kind", "text-shared", "--plan", pilot / "plan.json"]),
        ("science-bf16", science / "bf16-full", [project / "scienceqa_full_eval.py", "bf16"]),
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(project / ".hf"),
           "HF_DATASETS_CACHE": str(science / "datasets-cache"), "HF_HUB_OFFLINE": "1",
           "PYTHONUNBUFFERED": "1", "SCIENCEQA_RUN_ID": "bf16-reference-20261202",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    # The group worker waits on this same strict PID and reads the same GPU lock.
    with (root / f"gpu-{gpu}.lock").open("a") as device:
        fcntl.flock(device.fileno(), fcntl.LOCK_EX)
        while Path(f"/proc/{prior_pid}").exists():
            time.sleep(20)
        for name, target, argv in jobs:
            with (root / f"{name}.lock").open("a") as task:
                if not claim(task) or (target / "summary.json").exists():
                    continue
                while not idle(gpu):
                    time.sleep(15)
                for trial in [target, target.with_name(target.name + "-retry1")]:
                    if (trial / "summary.json").is_file():
                        break
                    log_path = trial.with_suffix(".run.log")
                    if trial.exists() or log_path.exists():
                        continue
                    with log_path.open("x") as log:
                        print(time.strftime("%F %T"), name, gpu, trial, flush=True)
                        rc = subprocess.run([python, *argv, "--output", trial], cwd=project, env=env,
                                            stdout=log, stderr=subprocess.STDOUT).returncode
                    if rc == 0 and (trial / "summary.json").exists():
                        break
                    print("Failed", rc, trial, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=int)
    parser.add_argument("prior_pid", type=int)
    args = parser.parse_args()
    run(args.gpu, args.prior_pid)
