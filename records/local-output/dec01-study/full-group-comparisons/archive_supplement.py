"""Fetch finished score pairs, per-item predictions and the evaluation manifest."""
import argparse
from getpass import getpass
import os
from pathlib import Path, PurePosixPath
import sys
import time

import paramiko
from archive_groups import GROUP, TARGET, bundle


def copy_ready(connection):
    datasets = {
        "text-shared128-paired": [("masquant-replication128-20261201/text-shared",
            ["summary.json", "samples.json", "per_question_scores.jsonl", "predictions.jsonl",
             "failures.jsonl", "token_trace.jsonl", "holdout_manifest.json", "group_manifest.json", "ablation.json"])],
        "remaining-images-paired": [],
        "scienceqa-paired": [(experiment, ["summary.json", "records.json", "manifest.json", "progress.jsonl"])
                             for experiment in ["masquant-full-w4a4-20261201/strict-science4241-maskfixed",
                                                "masquant-scienceqa-20261201/bf16-full"]],
    }
    with connection.open_sftp() as ftp:
        files = set(ftp.listdir(str(GROUP)))
        for task, names in [("ocrbench", ["ocrbench"]), ("textvqa", [f"text-part{i}" for i in range(4)])]:
            report = task + "-text-order-paired"
            datasets[report] = []
            if report + ".json" in files:
                import json
                for name in names:
                    with ftp.open(str(GROUP/("text-order-"+name+".done"))) as marker:
                        experiment = PurePosixPath(json.load(marker)["target"])
                    assert experiment.parent == GROUP
                    wanted = ["summary.json","samples.json","ablation.json","predictions.jsonl","failures.jsonl","token_trace.jsonl"]
                    if task == "textvqa":
                        wanted.extend(["per_question_scores.jsonl","holdout_manifest.json"])
                    datasets[report].append((str(experiment.relative_to(GROUP.parent)), wanted))
        for name, inputs in datasets.items():
            if name + ".json" not in files:
                continue
            paths = [GROUP / (name + ".json")]
            for dirname, expected in inputs:
                primary = GROUP.parent / dirname
                for run in [primary, primary.with_name(primary.name + "-retry1")]:
                    try:
                        if set(expected).issubset(ftp.listdir(str(run))):
                            break
                    except FileNotFoundError:
                        continue
                else:
                    raise FileNotFoundError(f"Missing per-item records for {dirname}")
                paths.extend(run / file for file in expected)
            bundle(connection, TARGET / (name + ".tgz"), paths)
            target = TARGET / (name + ".json")
            if not target.exists():
                temp = target.with_suffix(".partial.json")
                ftp.get(str(paths[0]), str(temp))
                temp.replace(target)
    return all((TARGET / (name + ".sha256.json")).is_file() for name in datasets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdin-password", action="store_true")
    args = parser.parse_args()
    password = sys.stdin.readline().rstrip("\r\n") if args.stdin_password else getpass()
    TARGET.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            with paramiko.SSHClient() as connection:
                connection.load_host_keys(os.path.expanduser("~/.ssh/known_hosts"))
                connection.connect("SERVER_ADDRESS", username="wujiaheng", password=password,
                                   timeout=12, look_for_keys=False, allow_agent=False)
                if copy_ready(connection):
                    break
        except (OSError, paramiko.SSHException, EOFError) as error:
            print(time.strftime("%F %T"), type(error).__name__, str(error)[:120], flush=True)
        time.sleep(90)
