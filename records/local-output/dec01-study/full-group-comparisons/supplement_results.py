"""Compute paired frozen-slice and reference comparisons as their runs finish."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from aggregate import load_scores, paired, prepare
from group_worker import methods, pilot, prior, read, root


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def finished(directory):
    for path in [directory, directory.with_name(directory.name + "-retry1")]:
        if (path / "summary.json").is_file():
            return path


def text128():
    control = finished(pilot / "text-shared")
    if not control:
        return
    plan = read(pilot / "plan.json")
    assert len(set(plan["image_ids"])) == 128
    scores = {}
    for label, path in [("text-shared", control), ("shared", pilot / "calA8-shared"),
                        ("modal", pilot / "calA8-modal")]:
        q = rows(path / "per_question_scores.jsonl")
        assert [r["question_id"] for r in q] == plan["question_ids"]
        assert [r["original_doc_id"] for r in q] == plan["original_doc_ids"]
        scores[label] = [r["score"] for r in q]
        assert np.isclose(np.mean(scores[label]), read(path / "summary.json")["results"]["textvqa_val"]["exact_match,none"])
    return {"n": 128, "scores": {key: 100 * np.mean(values) for key, values in scores.items()},
            "modal_vs_text_shared": paired(np.subtract(scores["modal"], scores["text-shared"]), plan["image_ids"])}


def remaining(images, questions):
    if not (root / "textvqa-full-paired.json").exists():
        return
    plan_path = prior / "remaining-image-plan.json"
    plan = read(plan_path)
    selected = plan["original_doc_ids"]
    assert len(selected) == len(set(selected)) == 3324
    image_ids = [images[i] for i in selected]
    assert len(set(image_ids)) == 2114 and [questions[i] for i in selected] == plan["question_ids"]
    vectors = {method: {} for method in methods}
    for task in read(root / "registered.json")["tasks"]:
        if task["task"] == "textvqa":
            folder = Path(read(root / (task["name"] + ".done"))["target"])
            ids = read(prior / task["plan"])["original_doc_ids"]
            vals = load_scores(task, folder, questions)
            assert len(ids) == len(vals) and not vectors[task["method"]].keys() & set(ids)
            vectors[task["method"]].update(zip(ids, vals))
    assert all(len(v) == 5000 for v in vectors.values())
    result = {m: np.array([v[i] for i in selected]) for m, v in vectors.items()}
    return {"plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(), "images": 2114, "questions": 3324,
            "scores": {m: 100 * v.mean() for m, v in result.items()},
            "modal_vs_shared": paired(result["calA8-modal"] - result["calA8-shared"], image_ids)}


def science():
    candidate = prior / "strict-science4241-maskfixed"
    reference = finished(root.parent / "masquant-scienceqa-20261201" / "bf16-full")
    if not reference or not (candidate / "summary.json").is_file():
        return
    manifests = [read(p / "manifest.json") for p in [reference, candidate]]
    for key in ["sha256", "yaml_sha256", "adapter_sha256", "scorer_sha256", "evaluation_sha256",
                "original_doc_ids", "subset", "max_new_tokens", "eos_bias", "dtype", "attention"]:
        assert manifests[0][key] == manifests[1][key], key
    assert manifests[0]["original_doc_ids"] == list(range(4241))
    values = {}
    for name, path in [("bf16", reference), ("strict", candidate)]:
        records = sorted(read(path / "records.json"), key=lambda r: r["original_doc_id"])
        assert [r["original_doc_id"] for r in records] == list(range(4241))
        flags = [r["has_image"] for r in records]
        if values:
            assert flags == mask
        mask = flags
        values[name] = np.asarray([r["score"] for r in records])
        assert np.isclose(values[name].mean(), read(path / "summary.json")["results"]["scienceqa"]["exact_match,none"])
    result = {}
    for kind, subset in [("all", np.arange(4241)), ("image", np.flatnonzero(mask)), ("text", np.flatnonzero(~np.array(mask)))]:
        fp, quant = values["bf16"][subset], values["strict"][subset]
        result[kind] = {"questions": len(subset), "bf16": 100*fp.mean(), "strict": 100*quant.mean(),
                        "strict_minus_bf16_pp": 100*(quant-fp).mean(), "wins": int((quant>fp).sum()),
                        "losses": int((quant<fp).sum())}
    return result


def full_order(images, questions, task):
    selected = [r for r in read(root/"registered.json")["tasks"] if r["method"] == "calA8-modal" and r["task"] == task]
    values = {"modal": [], "text-order": []}
    for spec in selected:
        other = "text-order-" + spec["plan"].split("-plan")[0]
        for label, method in [("modal", spec["name"]), ("text-order", other)]:
            marker = root / (method + ".done")
            if not marker.exists():
                return
            values[label].extend(load_scores(spec, Path(read(marker)["target"]), questions))
    assert all(len(v) == len(images) for v in values.values())
    scopes = {"all": np.arange(len(images))}
    if task == "textvqa":
        scopes["remaining_images"] = read(prior/"remaining-image-plan.json")["original_doc_ids"]
    result = {}
    for scope, ids in scopes.items():
        baseline, selected_model = np.array(values["text-order"])[ids], np.array(values["modal"])[ids]
        group_ids = np.array(images)[ids]
        result[scope] = {"n": len(ids), "images": len(set(group_ids)), "text_order": 100*baseline.mean(),
                         "modal": 100*selected_model.mean(), "paired": paired(selected_model-baseline, group_ids)}
    return result


if __name__ == "__main__":
    imgs, qids = prepare()
    while True:
        tasks = [(text128, (), "text-shared128-paired.json"), (remaining, (imgs["textvqa"], qids), "remaining-images-paired.json"),
                 (science, (), "scienceqa-paired.json")]
        tasks.extend((full_order, (ids, qids, task), f"{task}-text-order-paired.json") for task, ids in imgs.items())
        for fn, args, name in tasks:
            output = root / name
            if not output.exists():
                result = fn(*args)
                if result is not None:
                    temp = output.with_suffix(".partial")
                    temp.write_text(json.dumps(result, indent=2) + "\n")
                    temp.replace(output)
        if all((root / n).exists() for _, _, n in tasks):
            break
        time.sleep(30)
