"""Freeze calibration-only answer labels and six equal-byte hard rank interventions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from transformers import AutoTokenizer

from fit_widths import sha256
from qwen_vl_layout import projection_shapes


def save(path, value):
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    work, output = args.work.resolve(), args.output.resolve()
    output.mkdir(exist_ok=False)
    project = Path.home() / "masquant-repro"
    model = project / "models/Qwen2.5-VL-3B-Instruct"
    cache = project / "author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache"
    original_json = project / "author/masquant/dataset/sharegpt4v_instruct_gpt4-vision_cap100k_filtered_coco_image.json"
    raw = json.loads(original_json.read_text())[:128]
    prompts = torch.load(cache, map_location="cpu", weights_only=False, mmap=True)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    assistant_header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    answers, examples = {}, []
    for index, (sample, prompt) in enumerate(zip(raw, prompts)):
        conversations = sample["conversations"]
        question = [row["value"] for row in conversations if row["from"] == "human"][-1]
        question = question.replace("<image>", "").replace("\n", "")
        answer = [row["value"] for row in conversations if row["from"] == "gpt"][-1]
        prefix = prompt["input_ids"][0].tolist()
        decoded = tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
        assert prefix[-len(assistant_header):] == assistant_header and question in decoded
        assert tokenizer.encode(decoded, add_special_tokens=False) == prefix
        ids = tokenizer.encode(answer, add_special_tokens=False)
        assert ids and tokenizer.encode(decoded + answer, add_special_tokens=False) == prefix + ids
        # The terminal assistant EOS is deliberately absent from this content-only target.
        assert not set(ids) & set(tokenizer.all_special_ids)
        answers[index] = torch.tensor(ids, dtype=torch.int64)
        image = project / "data/calibration" / sample["image"]
        examples.append({"index": index, "source_id": sample.get("id"), "image": sample["image"],
                         "image_sha256": sha256(image), "prefix_tokens": len(prefix), "answer_tokens": len(ids),
                         "prefix_ids_sha256": hashlib.sha256(prompt["input_ids"].numpy().tobytes()).hexdigest(),
                         "answer_text_sha256": hashlib.sha256(answer.encode()).hexdigest()})
    assert len(prompts) == len(raw) == len(examples) == 128
    assert len({row["image_sha256"] for row in examples}) == 128
    order = list(range(128))
    random.Random(20261203).shuffle(order)
    splits = {"fit": sorted(order[:32]), "validation": sorted(order[32:64]), "reserved": sorted(order[64:])}
    torch.save(answers, output / "answer-content-ids.pt")
    allocation = json.loads((work / "rank-fast-stage/adaptive-rank-replay.json").read_text())
    shapes = projection_shapes(json.loads((model / "config.json").read_text()))
    baseline = allocation["uniform_rank_map"]
    budget = allocation["budget_bf16_bytes"]
    assert len(baseline) == 216 and budget == 262545408

    def projection(layer, kind):
        family = "self_attn" if kind in ("q_proj", "o_proj") else "mlp"
        return f"model.language_model.layers.{layer}.{family}.{kind}"

    def make_map(label, changes, equal=True):
        ranks = {**baseline}
        for name, delta in changes.items():
            assert ranks[name] == 102
            ranks[name] += delta
            assert ranks[name] in (51, 86, 118, 153)
        actual = sum(2 * sum(shapes[name]) * rank for name, rank in ranks.items())
        if equal:
            assert actual == budget
        data = {"budget_bf16_bytes": actual, "rank_map": ranks, "source": allocation["source"],
                "projection_count": 216, "rank_distribution": Counter(ranks.values()),
                "strategy": label, "changes": changes, "scope": "Frozen calibration-only rank-proxy diagnostic"}
        save(output / (label + ".json"), data)
        return {"name": label, "file": str(output / (label + ".json")), "changes": changes,
                "sha256": sha256(output / (label + ".json")), "budget_bf16_bytes": actual}

    save(output / "uniform-baseline.json", {"budget_bf16_bytes": budget, "rank_map": baseline,
                                             "source": allocation["source"], "projection_count": 216})
    candidates = []
    for kind in ("q_proj", "gate_proj"):
        for sign, label in ((1, "early-up"), (-1, "late-up")):
            candidates.append(make_map(f"{kind}-{label}",
                                       {projection(0, kind): sign * 51, projection(30, kind): -sign * 51}))
    for sign, label in ((1, "q-share-up"), (-1, "gate-share-up")):
        changes = {projection(i, "q_proj"): sign * 51 for i in range(13)}
        # 4096*51 == 13056*16; use 13 matched transfers of 417792 bytes.
        changes.update({projection(i, "gate_proj"): -sign * 16 for i in range(13)})
        candidates.append(make_map(label, changes))
    null_controls = [make_map("last-visual-" + kind, {projection(35, kind): 51}, equal=False)
                     for kind in ("q_proj", "o_proj", "gate_proj", "up_proj")]
    manifest = {"scope": "Calibration answer NLL only; all 128 images were previously used for author smoothing",
                "source": {"model": str(model), "cache": str(cache), "cache_sha256": sha256(cache),
                           "raw_json": str(original_json), "raw_json_sha256": sha256(original_json)},
                "labels": "Actual ShareGPT assistant content; cached user/image prefix unchanged; excludes header, EOS and PAD",
                "token_boundary_roundtrip_exact_samples": 128, "seed": 20261203, "splits": splits,
                "examples": examples, "candidates": candidates, "null_controls": null_controls,
                "negative_control_scope": "Last-block image Q/O/gate/up cannot affect later text answers; these checks change bytes and are not candidate performance arms",
                "primary_protocol": "Select one candidate on fit only; measure its frozen paired mean per-example answer NLL on validation; reserve64 for later confirmation",
                "comparison_labels": ["Signed zero-point directional gradient", "Mean squared directional gradient (not a Hessian)",
                                      "Frozen whitened CMC spectral energy", "Visual A4 reconstruction on fit32 only"]}
    save(output / "registered.json", manifest)
    print(json.dumps({"samples": 128, "unique_images": 128, "splits": {key: len(ids) for key, ids in splits.items()},
                      "maximum_combined_tokens": max(row["prefix_tokens"] + row["answer_tokens"] for row in examples),
                      "equal_budget_candidates": len(candidates), "structural_null_controls": len(null_controls),
                      "budget_bf16_bytes_each": budget}), flush=True)


if __name__ == "__main__":
    main()
