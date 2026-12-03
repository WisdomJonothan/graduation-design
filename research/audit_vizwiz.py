"""Audit the cross-task VizWiz paired comparison after both methods finish."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from audit_budget_pilot import paired, read_jsonl
from fit_widths import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    payload = args.manifest.read_bytes()
    manifest = json.loads(payload)
    items = manifest["items"]
    assert len(items) == manifest["n"] == 512
    modes = ("pooled", "modality_equal")
    folders = {mode: args.work / f"vizwiz512-{mode}" for mode in modes}
    final = args.work / "vizwiz512-paired.json"
    while not all((path / "done.json").is_file() for path in folders.values()):
        if not args.wait:
            return
        still_running = subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-f", "bash wait_vizwiz.sh"],
            stdout=subprocess.DEVNULL, check=False,
        ).returncode == 0
        if not still_running:
            raise RuntimeError("The VizWiz runner ended before completing both methods")
        time.sleep(90)
    scores = {}
    statuses = []
    for mode, path in folders.items():
        state = json.loads((path / "done.json").read_text())
        statuses.append((state["mapping_sha256"], state["width_map_sha256"], state["smoothing_sha256"],
                         state["rank_ratio"], state["scales_per_token"], state["max_new_tokens"], state["eos_bias"]))
        assert state["failures"] == 0 and state["method"] == mode
        rows = read_jsonl(path / "predictions.jsonl")
        assert [r["doc_id"] for r in rows] == list(range(len(items)))
        assert [r["image"] for r in rows] == [item["image"] for item in items]
        assert all(r["answerable"] == bool(item["answerable"]) for r, item in zip(rows, items))
        score = np.array([row["score"] for row in rows])
        reported = json.loads((path / "summary.json").read_text())
        assert reported["manifest_sha256"] == hashlib.sha256(payload).hexdigest()
        assert np.isclose(score.mean(), reported["score"])
        scores[mode] = score
    assert statuses[0] == statuses[1]
    answerable = np.array([bool(item["answerable"]) for item in items])
    pairs = {}
    for label, selected in {"overall": np.ones(len(items), dtype=bool), "answerable": answerable,
                            "unanswerable": ~answerable}.items():
        selected_scores = {mode: scores[mode][selected] for mode in modes}
        n = int(selected.sum())
        pairs[label] = {"n": n, "scores": {m: float(100 * v.mean()) for m, v in selected_scores.items()},
                        "modality_equal_minus_pooled": paired(selected_scores["modality_equal"], selected_scores["pooled"],
                                                            np.arange(n), n)}
    write_json(final, {"dataset": "VizWiz validation", "subset_seed": manifest["seed"], "results": pairs})
    print(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()

