"""Copy immutable, verified full-group results and their reproduction files to D."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import tarfile


GROUP = PurePosixPath("/homeB/wujiaheng/masquant-full-groups-20261201")
MAP = PurePosixPath("/homeB/wujiaheng/masquant-group64-20261201")
REG = PurePosixPath("/homeB/wujiaheng/masquant-full-w4a4-20261201")
PROJECT = PurePosixPath("/homeC/wujiaheng/masquant-repro")
TARGET = Path("D:/MASQuant复现/results/server-author/20261201归档/W4A4分组全量")


def read_json(ftp, path):
    with ftp.open(str(path)) as stream:
        return json.load(stream)


def command(ssh, program):
    _, data, error = ssh.exec_command(program, timeout=180)
    output = data.read().decode()
    if data.channel.recv_exit_status():
        raise RuntimeError(error.read().decode())
    return output


def digests(ssh, filenames):
    return {PurePosixPath(line.split(None, 1)[1]): line.split(None, 1)[0] for line in command(
        ssh, "sha256sum -- " + shlex.join(str(p) for p in filenames)).splitlines()}


def validate(archive, expected):
    with tarfile.open(archive, mode="r:gz") as src:
        members = src.getmembers()
        if len(members) != len(expected):
            raise ValueError("Incomplete archive")
        for member in members:
            path = PurePosixPath("/") / member.name
            with src.extractfile(member) as payload:
                h = hashlib.sha256()
                for data in iter(lambda: payload.read(1 << 20), b""):
                    h.update(data)
            if h.hexdigest() != expected[path]:
                raise ValueError(f"Hash mismatch for {path}")


def bundle(ssh, destination, filenames):
    marker = destination.with_suffix(".sha256.json")
    if destination.exists() and marker.exists():
        return
    expected = digests(ssh, filenames)
    assert set(expected) == set(filenames)
    if not destination.exists():
        temp = destination.with_suffix(".partial")
        archive_paths = shlex.join(str(p.relative_to("/")) for p in filenames)
        _, data, error = ssh.exec_command("tar -czf - -C / -- " + archive_paths, timeout=360)
        with temp.open("wb") as file:
            for chunk in iter(lambda: data.read(1 << 20), b""):
                file.write(chunk)
        if data.channel.recv_exit_status():
            raise RuntimeError(error.read().decode())
        validate(temp, expected)
        temp.replace(destination)
    else:
        validate(destination, expected)
    marker.write_text(json.dumps({str(k): v for k, v in expected.items()}, indent=2))


def sync(ssh):
    TARGET.mkdir(parents=True, exist_ok=True)
    with ssh.open_sftp() as ftp:
        group_files = set(ftp.listdir(str(GROUP)))
        reg = read_json(ftp, GROUP / "registered.json")
        bundle(ssh, TARGET / "reproduction-inputs.tgz",
               [GROUP / name for name in ["registered.json", "group_worker.py", "aggregate.py"]]
               + [PurePosixPath(path) for path in reg["sha256"]]
               + [MAP / "mapping.json", MAP / "calibration.log"])
        if "remaining_groups.py" in group_files:
            bundle(ssh, TARGET / "remaining-images-inputs.tgz",
                   [GROUP / "remaining_groups.py", REG / "remaining-image-plan.json"])
        for task in reg["tasks"]:
            basename = task["name"]
            marker = basename + ".done"
            if marker not in group_files:
                continue
            completed = read_json(ftp, GROUP / marker)
            directory = PurePosixPath(completed["target"])
            assert directory.parent == GROUP
            files = set(ftp.listdir(str(directory)))
            wanted = ["summary.json", "samples.json", "predictions.jsonl", "failures.jsonl",
                      "evaluation-plan.json", "group_manifest.json", "token_trace.jsonl"]
            if task["task"] == "textvqa":
                wanted += ["holdout_manifest.json", "per_question_scores.jsonl"]
            assert set(wanted) <= files
            bundle(ssh, TARGET / (basename + ".tgz"),
                   [GROUP / marker, GROUP / (directory.name + ".log")] + [directory / name for name in wanted])
        for name in ["ocrbench-full-paired.json", "textvqa-full-paired.json",
                     "textvqa-remaining-images-paired.json"]:
            if name in group_files and not (TARGET / name).exists():
                temp = TARGET / (name + ".partial")
                ftp.get(str(GROUP / name), str(temp))
                assert hashlib.sha256(temp.read_bytes()).hexdigest() == digests(ssh, [GROUP / name])[GROUP / name]
                temp.replace(TARGET / name)
    return {task["name"]: (TARGET / (task["name"] + ".sha256.json")).exists() for task in reg["tasks"]}
