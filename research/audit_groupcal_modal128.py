"""Paired development analysis of the frozen A4-calibrated contiguous and reordered pilots."""

import argparse
from pathlib import Path

import numpy as np

from audit_splitq128_matched import contrast, input_digest, records
from queue_groupcal_modal128 import ARMS, STAGE, read, require, save, sha


PLAN_SHA = "acdf31416f8793f27d305423e211731d96bb9c0daabb645f2b76f7f0f38e717a"
OLD_SCALE = "7ba53f1ef4f3c5d0aa110c1a8099013eee114a3caf1c64613babdde8c973d638"
TASK = "textvqa_val"
TENSORS = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}


def indexed(values):
    rows = sorted(values, key=lambda x: x["doc_id"])
    require([r["doc_id"] for r in rows] == list(range(128)), "Incomplete or duplicated local IDs")
    return rows


def load_arm(folder, plan, require_four):
    copied = folder / "evaluation-plan.json"
    if copied.exists():
        require(read(copied) == plan, f"Copied evaluation plan changed: {folder}")
    holdout = read(folder / "holdout_manifest.json")
    ids, qids, images = (plan[k] for k in ("original_doc_ids", "question_ids", "image_ids"))
    require(
        holdout["original_doc_ids"] == ids and holdout["question_ids"] == qids,
        f"Incorrect original IDs: {folder}",
    )
    require(not list(records(folder / "failures.jsonl")), f"Failures: {folder}")
    samples = indexed(read(folder / "samples.json")[TASK])
    sr = indexed(records(folder / "per_question_scores.jsonl"))
    tr = indexed(records(folder / "token_trace.jsonl"))
    pr = indexed(records(folder / "predictions.jsonl"))
    tensor_path = folder / "input_tensor_trace.jsonl"
    tensors = indexed(records(tensor_path)) if tensor_path.is_file() else None
    require(not require_four or tensors is not None, f"New A4 pilot has no four-tensor trace: {folder}")
    witnesses, scores = [], []
    for i, (sample, score, trace, pred) in enumerate(zip(samples, sr, tr, pr)):
        doc = sample["doc"]
        require(
            doc["question_id"] == score["question_id"] == qids[i]
            and score["original_doc_id"] == ids[i]
            and doc["flickr_original_url"] == images[i],
            f"Question or image differs at {folder}:{i}",
        )
        require(
            pred["failure"] is None
            and sample["filtered_resps"] == [pred["prediction"]]
            and sample["resps"] == [[pred["prediction"]]]
            and sample["exact_match"] == score["score"]
            and 0 <= score["score"] <= 1,
            f"Official scoring input disagrees with prediction: {folder}:{i}",
        )
        prompt, gen, local, task, split = sample["arguments"]
        require(
            (local, task, split) == (i, TASK, "validation")
            and gen == {"temperature": 0, "top_p": None, "num_beams": 1, "max_new_tokens": 128}
            and trace["use_cache"] is True
            and trace["effective_eos_id"] == 151645
            and trace["eos_bias"] == 0
            and trace["input_ids"]
            and 0 < len(trace["output_ids"]) <= 128,
            f"Generation protocol differs: {folder}:{i}",
        )
        token = input_digest(trace["input_ids"])
        actual = None
        if tensors is not None:
            t = tensors[i]
            actual = t["inputs"]
            require(
                t["original_doc_id"] == ids[i]
                and t["question_id"] == qids[i]
                and set(actual) == TENSORS
                and actual["input_ids"] == token
                and all(
                    v["shape"] and len(v["sha256"]) == 64 and v["dtype"].startswith("torch.")
                    for v in actual.values()
                ),
                f"Invalid tensor witness: {folder}:{i}",
            )
        witnesses.append((doc["question"], doc["answers"], prompt, token, actual))
        scores.append(score["score"])
    summary = read(folder / "summary.json")
    official = summary["results"][TASK]["exact_match,none"]
    exe = summary["execution"]
    require(
        abs(np.mean(scores) - official) < 1e-10
        and exe["dataset_revision"] == "9c0699cd19768ac5ab97568f6b3cbac4c0062884"
        and exe["dtype"] == "torch.bfloat16"
        and exe["attention"] == "flash_attention_2"
        and Path(exe["model"]).name == "Qwen2.5-VL-3B-Instruct",
        f"Wrong model, evaluator or aggregate: {folder}",
    )
    hashes = {
        f: sha(folder / f)
        for f in ("per_question_scores.jsonl", "token_trace.jsonl", "samples.json", "summary.json")
    }
    if tensors is not None:
        hashes[tensor_path.name] = sha(tensor_path)
    return (
        np.array(scores, dtype=float),
        witnesses,
        {
            "source": str(folder),
            "raw_sha256": hashes,
            "input_ids_rehashed": 128,
            "four_tensor_trace_rows": 128 if tensors is not None else 0,
        },
    )


def audit(stage, training):
    history = stage.parent / "masquant-replication128-20261201"
    budget = stage.parent / "masquant-budget-20261202"
    plan_path = history / "plan.json"
    require(sha(plan_path) == PLAN_SHA, "Require the original 128-image development plan")
    plan = read(plan_path)
    require(
        all(
            len(plan[k]) == len(set(plan[k])) == 128
            for k in ("question_ids", "image_ids", "original_doc_ids")
        ),
        "Distinct images/IDs required",
    )
    bank = read(training / "contiguous64-cmc-done.json")
    order = read(stage / "modal-order-done.json")
    require(
        bank["verified"] is order["verified"] is True
        and bank["scales_sha256"] == order["smoothing_sha256"]
        and bank["cmc_sha256"] == order["cmc_sha256"],
        "Modal and contiguous calibration provenance differs",
    )
    folders = {}
    for arm, (ratio, cost) in ARMS.items():
        for name, root, mk in (
            ("modal", stage, "modal-eval-done.json"),
            ("contiguous", training, "contiguous64-eval-done.json"),
        ):
            folder = root / arm
            done = read(folder / mk)
            require(
                done["verified"] is True
                and done["cmc_bf16_bytes"] == cost
                and done["rank_ratio"] == ratio
                and done["scales_per_token"] == 13104
                and done["smoothing_sha256"] == bank["scales_sha256"]
                and done["cmc_sha256"] == bank["cmc_sha256"]
                and done["failures"] == 0
                and done["questions"] == 128
                and done["input_tensor_trace_sha256"] == sha(folder / "input_tensor_trace.jsonl"),
                f"Invalid matched endpoint: {folder}",
            )
            if name == "modal":
                require(
                    done["mapping_sha256"] == order["mapping_sha256"], "Wrong learned modal ordering"
                )
            else:
                require(
                    done["activation_order"] == "identity",
                    "Contiguous control uses a different ordering",
                )
            folders[f"A4_{name}_{ratio}"] = (folder, True)
    for label, variant in (("modal", "modal"), ("contiguous", "group64")):
        folder = history / ("calA8-" + variant)
        record = read(folder / "group_manifest.json")
        meta = record["mapping_meta"]
        require(
            record["variant"] == variant
            and record["weights_changed"] is record["CMC_changed"] is False
            and meta["scale_sha256"] == OLD_SCALE
            and Path(meta["cmc"]).name == "cmc-rank02.pt"
            and meta["group"] == 64
            and meta["scales_per_token_group64"] == 13104,
            f"Wrong A8 rank-0.2 reference: {folder}",
        )
        folders[f"A8_{label}_0.2"] = (folder, False)
    low = budget / "group64-modal-rank.05-128"
    d = read(low / "done.json")
    require(
        d["method"] == "group64-modal"
        and d["rank_ratio"] == 0.05
        and d["smoothing_sha256"] == OLD_SCALE
        and d["cmc_bf16_bytes"] == 262545408
        and d["scales_per_token"] == 13104
        and d["failures"] == 0,
        "Wrong historical low-rank A8 input",
    )
    folders["A8_modal_0.05"] = (low, False)
    scores, witnesses, origins = {}, {}, {}
    for label, (folder, new) in folders.items():
        scores[label], witnesses[label], origins[label] = load_arm(folder, plan, new)
    base = witnesses["A4_contiguous_0.2"]
    for label, rows in witnesses.items():
        for i, (value, ref) in enumerate(zip(rows, base)):
            require(
                value[:4] == ref[:4],
                f"Question/answers/prompt or actual input token mismatch: {label}:{i}",
            )
            if value[4] is not None:
                require(value[4] == ref[4], f"Input tensors differ: {label}:{i}")
    images = plan["image_ids"]
    contrasts = {}
    for ratio in (0.2, 0.05):
        new = scores[f"A4_modal_{ratio}"]
        for ctrl in (f"A4_contiguous_{ratio}", f"A8_modal_{ratio}"):
            contrasts[f"A4_modal_{ratio} minus {ctrl}"] = contrast(new, scores[ctrl], images, 4)
    # Additional, descriptive interaction among the four matched high-rank arms.
    interaction = contrast(
        scores["A4_modal_0.2"] - scores["A4_contiguous_0.2"],
        scores["A8_modal_0.2"] - scores["A8_contiguous_0.2"],
        images,
        1,
    )
    return {
        "scope": "Previously examined TextVQA-128 development images; exploratory paired measures.",
        "questions": 128,
        "distinct_images": 128,
        "plan_sha256": PLAN_SHA,
        "sources": origins,
        "scores_percent": {k: float(v.mean() * 100) for k, v in scores.items()},
        "prelisted_four_comparisons": contrasts,
        "high_rank_ordering_by_calibration_descriptive": interaction,
        "bootstrap": {
            "unit": "image",
            "replicates": 20000,
            "seed": 2,
            "family_size_prelisted": 4,
            "adjusted_interval_percent": 98.75,
        },
        "matched_inputs": "All arms compared on actual input IDs, prompts, image IDs, question IDs and references. "
        "All four A4 arms must match every input_ids, attention_mask, pixel_values and image_grid_thw tensor digest. "
        "Historical arms without four-tensor traces support token equality only; see per-arm trace counts.",
        "interpretation": "Changing calibration changes its learned scales, its CMC and, for modal grouping, its ordering. "
        "The within-A4 matched-rank contrast holds the checkpoint and CMC fixed.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=STAGE)
    p.add_argument(
        "--training-stage", type=Path, default=STAGE.parent / "masquant-train-group64-20261203"
    )
    args = p.parse_args()
    stage = args.stage.resolve()
    result = audit(stage, args.training_stage.resolve())
    path = stage / "modal-matched128-paired.json"
    if path.exists():
        require(read(path) == result, "Existing result differs from the current raw sources")
    else:
        save(path, result)
    print(path, flush=True)


if __name__ == "__main__":
    main()
