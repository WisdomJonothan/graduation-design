"""Re-validate a completed (but base-rejected) 15-epoch calibration attempt and
write its observations.json + full-done.json in the schema factorial_common expects.

Usage: finalize_attempt.py --stage <stage dir> --attempt <attempt dir> --epochs 15
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--attempt", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    stage, attempt = a.stage.resolve(), a.attempt.resolve()
    epochs = a.epochs

    logs = list((attempt / "training").glob("*/log_rank*.txt"))
    paths = list((attempt / "training").glob("*/mas_parameters.pth"))
    assert len(logs) == len(paths) == 1 and logs[0].parent == paths[0].parent, "missing unique output"
    entries = re.findall(
        r"layer (\d+) iter (\d+) loss:(\S+) norm:(\S+) max memory_allocated (\S+)",
        logs[0].read_text(encoding="utf8"),
    )
    assert len(entries) == 36 * epochs, f"expected {36 * epochs} records, got {len(entries)}"
    assert {(int(i), int(e)) for i, e, *_ in entries} == {
        (i, e) for i in range(36) for e in range(epochs)
    }, "incomplete 36xN epoch records"
    assert all(math.isfinite(float(v)) for entry in entries for v in entry[2:]), "nonfinite metric"

    import torch

    scales = torch.load(paths[0], weights_only=True, map_location="cpu")
    assert set(scales) == set(range(36)), "checkpoint layers"
    assert all(
        params and all(torch.isfinite(v).all() for v in params.values()) for params in scales.values()
    ), "nonfinite scale checkpoint"

    obs = json.loads((attempt / "observations.json").read_text())
    assert obs["attempted_steps"] == obs["actual_adamw_steps"] == 128 * epochs * 36, "step count"
    assert not obs["unstable_steps"], "unstable steps"
    obs["verified"] = True
    obs["checkpoint"] = str(paths[0])
    obs["checkpoint_sha256"] = digest(paths[0])
    obs["complete_layers"] = 36
    obs["epoch_records"] = 36 * epochs
    obs["original_log"] = str(logs[0])
    obs["author_log_peak_allocated_mib"] = max(float(e[-1]) for e in entries)
    obs["scheduled_minus_executed_adamw_steps"] = 128 * epochs * 36 - obs["actual_adamw_steps"]
    assert obs["scheduled_minus_executed_adamw_steps"] == 0
    write(attempt / "observations.json", obs)

    done = dict(obs)
    done.update(
        phase="full",
        returncode=0,
        attempt=str(attempt),
        registration_sha256=digest(stage / "training-registered.json"),
        verified=True,
    )
    write(stage / "full-done.json", done)
    print(json.dumps({k: done[k] for k in ("phase", "verified", "epoch_records", "complete_layers",
                                           "attempted_steps", "checkpoint_sha256")}, indent=1))


if __name__ == "__main__":
    main()
