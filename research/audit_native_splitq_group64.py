"""CPU re-score of archived native SplitQ and group64 against the original parquet rows."""

import argparse
import ast
import copy
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def load_scorers(tasks):
    # Execute the actual scoring definitions without importing the lmms GPU model registry.
    ctx = {"re": re, "statistics": statistics}
    provenance = {}
    for filename, name in [("_task_utils/vqa_eval_metric.py", "EvalAIAnswerProcessor"),
                           ("textvqa/utils.py", "textvqa_process_results"),
                           ("ocrbench/utils.py", "ocrbench_process_results")]:
        path = tasks / filename
        code = ast.parse(path.read_text(encoding="utf-8"))
        node, = [v for v in code.body if getattr(v, "name", None) == name]
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ctx)
        provenance[name] = {"source": str(path), "sha256": digest(path)}
    return ctx, provenance


def canonical(root, snapshot):
    texts = sorted((root / "data/textvqa-val").glob("validation-*-of-00003.parquet"))
    ocr = root / "data/ocrbench-test.parquet"
    assert len(texts) == 3
    provenance = {}
    for task, paths in [("lmms-lab/textvqa", texts), ("echo840/OCRBench", [ocr])]:
        hashes = {Path(f).name: h for f, h in snapshot[task]["source_parquet_sha256"].items()}
        for p in paths:
            h = digest(p)
            assert h == hashes[p.name], p
            provenance[str(p)] = h
    docs = {"textvqa": [], "ocrbench": []}
    groups = {"textvqa": [], "ocrbench": []}
    for p in texts:
        cols = ["question_id", "image_id", "question", "answers"]
        for row in pq.read_table(p, columns=cols).to_pylist():
            groups["textvqa"].append(row.pop("image_id"))
            docs["textvqa"].append(row)
    for batch in pq.ParquetFile(ocr).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            groups["ocrbench"].append(hashlib.sha256(row.pop("image")["bytes"]).hexdigest())
            docs["ocrbench"].append(row)
    assert [len(docs[k]) for k in ["textvqa", "ocrbench"]] == [5000, 1000]
    assert len({r["question_id"] for r in docs["textvqa"]}) == 5000
    return docs, groups, provenance


def by_id(rows, key="doc_id"):
    ids = {int(row[key]): row for row in rows}
    assert len(ids) == len(rows)
    return ids


def get_splitq(stage):
    src = stage / "SplitQ全量"
    # Original OCR detailed records were saved in the earlier sync; verify against final run.
    ocr_src = stage / "SplitQ进度" / "ocrbench-samples_ocrbench.json"
    merged = {"textvqa": by_id(read(src / "samples_textvqa_val.json")),
              "ocrbench": by_id(read(ocr_src))}
    final_hash = read(src / "report.json")["checkpoint_sha256"]
    for name in ["textvqa-0", "textvqa-1", "textvqa-2", "textvqa-3", "textvqa-long", "ocrbench"]:
        assert read(src / f"{name}-run.json")["checkpoint_sha256"] == final_hash
        assert not lines(src / f"{name}-failures.jsonl")
        task = "ocrbench" if name == "ocrbench" else "textvqa"
        part = read(src / f"{name}-partition.json")
        ids = part["original_doc_ids"]
        if ids is None:
            assert task == "ocrbench"
            ids = list(range(part["count"]))
        predictions = by_id(lines(src / f"{name}-predictions.jsonl"))
        assert set(predictions) == set(range(len(ids)))
        for i, oid in enumerate(ids):
            row = merged[task][oid]
            assert "verified_partition" not in row and predictions[i]["failure"] is None
            assert [predictions[i]["prediction"]] == row["filtered_resps"]
            row["verified_partition"] = name
    assert all("verified_partition" in row for task in merged.values() for row in task.values())
    return merged


def get_mas(stage, high=False):
    src = stage / ("group64高秩原始" if high else "自适应CMC全量")
    merged = {"textvqa": {}, "ocrbench": {}}
    for i in range(5):
        text = i < 4
        tag = f"part{i}" if text else "ocrbench"
        task = "textvqa" if text else "ocrbench"
        if high:
            tag = f"text-part{i}" if text else tag
            base = src / f"calA8-modal-{tag}.try1"
            fname = lambda name: base / name
        else:
            fname = lambda name: src / f"{tag}-{name}"
        rows = by_id(read(fname("samples.json"))["textvqa_val" if text else task])
        if text:
            ids = by_id(lines(fname("per_question_scores.jsonl")))
            assert set(ids) == set(rows)
        for irow, row in rows.items():
            if text:
                saved = ids[irow]
                assert (saved["question_id"], saved["score"]) == (row["doc"]["question_id"], row["exact_match"])
                oid = saved["original_doc_id"]
            else:
                oid = irow
            assert oid not in merged[task]
            merged[task][oid] = row
    return merged


def common_rescore(task, rows, docs, scorers):
    assert set(rows) == set(range(len(docs)))
    scores = []
    refs_exact = refs_normalized = stored_diffs = 0
    raw_filtered = 0
    normalizer = scorers["EvalAIAnswerProcessor"]()
    for idx, doc in enumerate(docs):
        row = rows[idx]
        saved = row["doc"]
        assert row["resps"] and len(row["filtered_resps"]) == 1
        raw_filtered += row["resps"][0] != row["filtered_resps"]
        assert doc["question"] == saved["question"]
        if task == "textvqa":
            assert doc["question_id"] == saved["question_id"] == row["submission"]["question_id"]
            clean = lambda xs: [normalizer(s) for s in xs]
            refs_exact += saved["answers"] == doc["answers"]
            refs_normalized += clean(saved["answers"]) == clean(doc["answers"])
            score = scorers["textvqa_process_results"](copy.deepcopy(doc), row["filtered_resps"])["exact_match"]
            stored = row["exact_match"]
        else:
            assert all(saved[k] == doc[k] for k in ("dataset", "question_type", "answer"))
            refs_exact += 1
            refs_normalized += 1
            score = scorers["ocrbench_process_results"](doc, row["filtered_resps"])["ocrbench_accuracy"]["score"]
            stored = row["ocrbench_accuracy"]["score"]
        scores.append(score)
        stored_diffs += abs(score - stored) > 1e-9
    return np.array(scores), {"n_original_rows": len(rows), "identical_question_strings": len(rows),
            "exact_reference_lists": refs_exact, "reference_lists_equal_after_official_normalization": refs_normalized,
            "rescore_mismatch_vs_saved_per_item": stored_diffs, "raw_vs_filtered_prediction_diff": raw_filtered,
            "score_pp": round(statistics.mean(scores) * 100, 8)}


def paired(left, right, groups):
    delta = left - right
    _, gid = np.unique(groups, return_inverse=True)
    sizes = np.bincount(gid)
    sums = np.bincount(gid, weights=delta)
    rng = np.random.default_rng(20261203)
    boot = []
    for _ in range(50):
        draws = rng.integers(len(sizes), size=(100, len(sizes)))
        boot.extend(100 * sums[draws].sum(1) / sizes[draws].sum(1))
    return {"delta_pp": round(float(delta.mean() * 100), 8),
            "win_tie_loss": [int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            "unique_image_clusters": len(sizes), "paired_image_cluster_bootstrap95_pp": np.percentile(boot, [2.5, 97.5]).tolist()}


def budget(root, stage, fixed):
    mapping_file = HERE.parent / "dec01-study/results/group-mapping-audit-20261201/summary.json"
    mapping = read(mapping_file)
    split = fixed / "SplitQ"
    native_budget = split / "评测/logical-decoder-budget.json"
    b = read(native_budget)
    ckpt = read(split / "作者训练/manifest.json")
    assert ckpt["complete"] and ckpt["checkpoint"]["sha256"] == b["splitq_checkpoint_sha256"]
    c = ckpt["config"]
    f = b["factors_and_values"]
    values = f["decoder_weight_values"]
    trainlog, = (root / "results/server-author/w4a8-work/training").glob("*/log_rank*.txt")
    logs = trainlog.read_text(encoding="utf-8").splitlines()
    assert all(s in logs[0] for s in ["nsamples=128", "batch_size=1", "seed=2", "let_lr=0.05", "epochs=2", "abits=8"])
    cal_secs = float(re.search(r"INFO ([\d.]+)$", logs[-1]).group(1))
    ranks = read(fixed / "cmc-rank-replay.json")["stats"]
    resident = mapping["modal_perm_inverse_runtime_bytes"]
    fitted = read(stage / "自适应CMC全量/part0-budget-run.json")
    assert fitted["cmc_bf16_bytes"] == ranks["0.05"]["bf16_runtime_bytes"] and fitted["scales_per_token"] == 13104
    masses = {}
    for variant, key in [("fitted_rank05", "0.05"), ("uniform_rank02", "0.2")]:
        factor = ranks[key]["bf16_runtime_bytes"]
        masses[variant] = {"decoder_linear_weight_values": values,
                "decoder_linear_main_WA_bits": [4, 4], "main_logical_packed_weight_bytes": values // 2,
                "CMC_BF16_values": factor // 2, "CMC_BF16_bytes": factor,
                "permutation_plus_inverse_runtime_bytes": resident, "dynamic_scales_per_token": 13104,
                "listed_weight_plus_factor_bytes_excl_permutations": values // 2 + factor,
                "listed_weight_plus_factor_plus_permutation_bytes": values // 2 + factor + resident,
                "calibration": {"smoothing_WA_bits":[4,8], "samples":128, "epochs":2, "batch":1, "lr":0.05,
                        "seed":2, "original_smoothing_quantization_seconds_only":cal_secs,
                        "total_seconds_including_whitening_CMC_ordering_and_replay":None}}
    masses["native_splitq"] = {"decoder_linear_main_WA_bits":b["nominal_main_WA_bits"],
            "isolated_WA_bits":b["outlier_branch_WA_bits"], "CWS_MAC_WA_bits":b["CWS_MAC_WA_bits"],
            **f, "effective_weight_bits_before_extra_factors":b["effective_weight_bits_before_extra_factors"],
            "actual_isolated_fraction_of_all_decoder_linear_weight_values":f["W8_isolated_weight_values"] / values,
            "main_and_isolated_logical_packed_weight_bytes":b["packed_weight_payload_bytes"],
            "CWS_BF16_values":f["CWS_factor_bytes_BF16"]//2, "MAC_BF16_values":f["MAC_factor_bytes_BF16"]//2,
            "listed_weight_plus_factor_bytes_excl_transforms_masks_and_scales":b["packed_weight_payload_bytes"]+f["CWS_factor_bytes_BF16"]+f["MAC_factor_bytes_BF16"],
            "transform_mask_and_index_runtime_bytes":None,
            "calibration": {k:c[k] for k in ["nsamples","epochs","cali_bsz","flat_lr","seed"]},
            "native_training_completed_layers":len(ckpt["metrics"]),
            "optimizer_updates_each_layer":sorted({m["steps"] for m in ckpt["metrics"]}),
            "logged_training_seconds":None}
    return {"methods":masses,"source_files":[str(x) for x in [mapping_file, native_budget, split/"作者训练/manifest.json",
            trainlog, fixed/"cmc-rank-replay.json",stage/"自适应CMC全量/part0-budget-run.json"]],
            "scope":"Logical weights of seven decoder projections per layer with listed extras. No measured packed implementation size or end-to-end memory. Excludes unquantized modules, quantizer scales/clips, calibration-only tensors, KV cache, activations and kernels. Runtime perm bytes assume audited int64 perm+inverse for both modalities; SplitQ transforms/indices excluded. Costing scopes must be stated."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/MASQuant复现"))
    args = parser.parse_args()
    root = args.root
    base = root / "results/server-author"
    stage = base / "20261203阶段结果"
    fixed = base / "20261202固定预算实验"
    scorers, sources = load_scorers(root / ".deps/lmms_eval/tasks")
    docs, groups, inputs = canonical(root, read(fixed / "SplitQ/eval-snapshots.json"))
    methods = {"native_splitq":get_splitq(stage), "fitted_rank05":get_mas(stage)}
    high_dir = stage / "group64高秩原始"
    names = [f"text-part{i}" for i in range(4)] + ["ocrbench"]
    missing = [str(high_dir / f"calA8-modal-{n}.try1" / file) for n in names
               for file in (["samples.json","per_question_scores.jsonl"] if n.startswith("text") else ["samples.json"])
               if not (high_dir / f"calA8-modal-{n}.try1" / file).is_file()]
    if not missing:
        methods["uniform_rank02"] = get_mas(stage, high=True)
    results = {}
    for task in docs:
        result = {"methods":{}, "paired":{}}
        scores = {}
        for method, runs in methods.items():
            scores[method], detail = common_rescore(task,runs[task],docs[task],scorers)
            detail["prompt_text_identical_to_splitq_n"] = sum(
                row["arguments"][0] == methods["native_splitq"][task][idx]["arguments"][0]
                for idx, row in runs[task].items())
            result["methods"][method] = detail
        for idx,left in enumerate(scores):
            for right in list(scores)[idx+1:]:
                result["paired"][f"{left}_minus_{right}"] = paired(scores[left],scores[right],groups[task])
        results[task] = result
    historical = read(fixed / "four-group64-matched.json")
    report = {"model":"Qwen2.5-VL-3B-Instruct","tasks":results,
            "high_rank_archived_aggregate_pp":{t:v["scores"]["modality_specific_orders"]["score"] for t,v in historical["tasks"].items()},
            "missing_raw_files_for_high_rank_rescore":missing,
            "bootstrap":"5000 draws of image clusters, seed 20261203; text grouped by parquet image_id, OCR by SHA256 of raw image bytes. Descriptive unadjusted intervals.",
            "source_parquets_match_splitq_snapshot":inputs,"scorers":sources,
            "score_input":"Original stored filtered responses, matched to original parquet question row. Text answer arrays supplied fresh per score; OCR scoreboard is 100 * hits / 1000.",
            "splitq_sources":[str(stage/"SplitQ全量"),str(stage/"SplitQ进度/ocrbench-samples_ocrbench.json")],
            "fitted_source":str(stage/"自适应CMC全量"), "high_rank_aggregate_source":str(fixed/"four-group64-matched.json"),
            "inference_provenance":"Input token IDs, postprocessed pixel tensors and generation traces are absent from SplitQ final archive; equality of those tensors is unverified. An identical prompt string is weaker than identical model input.",
            "budgets":budget(root, stage, fixed)}
    path = HERE / "native-splitq-group64-cpu-audit.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(path)
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
