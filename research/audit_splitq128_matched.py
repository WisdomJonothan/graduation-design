"""Match the frozen SplitQ isolated-branch W4A4 arm with MAS TextVQA answers by original ID."""

import argparse
import copy
import glob
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def by_id(rows):
    result = {}
    for row in rows:
        i = int(row["doc_id"])
        if i in result:
            raise ValueError(f"Duplicate partition row {i}")
        result[i] = row
    return result


def input_digest(ids):
    """Match splitq_isolation_intervention.tensor_digest on a single int64 token sequence."""
    arr = np.asarray(ids, dtype="<i8").reshape(1, -1)
    h = hashlib.sha256(str((tuple(arr.shape), "torch.int64")).encode())
    h.update(arr.tobytes())
    return {"dtype":"torch.int64", "shape":list(arr.shape), "sha256":h.hexdigest()}


def splitq(bridge):
    plan = read(bridge / "plan.json")
    ids, qids, images = (plan[k] for k in ("original_doc_ids", "question_ids", "image_ids"))
    source = bridge / "independent-plan.json"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == plan["source_plan_sha256"]
    if any(len(set(values)) != 128 or len(values) != 128 for values in (ids,qids,images)):
        raise ValueError("Requires the 128 distinct questions and 128 distinct images in the 128-image confirmation")
    arm = bridge / "isolated-w4a4"
    done = read(arm / "intervention-done.json")
    assert (done["isolated_weight_bits"],done["isolated_activation_bits"],done["failures"]) == (4,4,0)
    for key in ("original_doc_ids","question_ids","image_ids"):
        assert done["plan"][key] == plan[key]
    assert not list(records(arm / "failures.jsonl"))
    samples = by_id(read(arm / "samples_textvqa_val.json"))
    traces = by_id(records(arm / "token_trace.jsonl"))
    predictions = by_id(records(arm / "predictions.jsonl"))
    assert list(range(128)) == sorted(samples) == sorted(traces) == sorted(predictions)
    compare, scores = {}, []
    for i, (oid, qid) in enumerate(zip(ids,qids)):
        row, trace, pred = samples[i], traces[i], predictions[i]
        assert oid == trace["original_doc_id"] == pred["original_doc_id"]
        assert qid == row["doc"]["question_id"] == row["submission"]["question_id"]
        assert row["filtered_resps"] == [pred["prediction"]]
        assert row["resps"] == [row["filtered_resps"]]
        scores.append(row["exact_match"])
        compare[oid] = (row,trace)
    native = read(bridge / "isolation-paired.json")
    assert native["questions"] == 128 and native["native_endpoint_exact"]
    registered = read(bridge / "registered.json")
    assert registered["source_sha256"]["plan.json"] == hashlib.sha256((bridge/"plan.json").read_bytes()).hexdigest()
    for i, oid in enumerate(ids):
        url = compare[oid][0]["doc"]["flickr_original_url"]
        assert hashlib.sha256(url.encode()).hexdigest() == images[i]
    assert abs(float(np.mean(scores)*100) - native["scores"]["isolated-w4a4"]) < 1e-8
    return plan, compare, np.array(scores, dtype=float)


def sample_paths(names):
    found = set()
    for name in names:
        candidates = [Path(p) for p in glob.glob(name)]
        if not candidates:
            raise FileNotFoundError(name)
        for p in candidates:
            if p.is_file():
                if p.name != "samples.json" and not p.name.endswith("-samples.json"):
                    raise ValueError(f"Provide a MAS samples file or partition directory: {p}")
                found.add(p.resolve())
            else:
                paths = [p / "samples.json"] if (p / "samples.json").is_file() else list(p.glob("part*-samples.json"))
                if not paths:
                    raise ValueError(f"Point at the actual text partition(s) or flat part*-samples.json archive: {p}")
                found.update(f.resolve() for f in paths)
    return sorted(found)


def trace_witness(row, split, response, decode):
    witness = {"tokens":input_digest(row["input_ids"]) == split["inputs"]["input_ids"],
               "eos":row["effective_eos_id"] == split["generation"]["eos_token_id"],
               "cache":row["use_cache"] == split["generation"]["use_cache"]}
    if decode:
        witness["postprocess"] = decode(row["output_ids"]) == response
    return witness


def mas(names, plan, reference, rescore, decode, overlay=None):
    ids = plan["original_doc_ids"]
    selected = {}
    saved = {}
    witnesses = {}
    configs_match = 0
    paths = sample_paths(names)
    for path in paths:
        def sibling(name):
            return path.with_name(path.name.removesuffix("samples.json") + name)

        samples = by_id(read(path)["textvqa_val"])
        idscores = by_id(records(sibling("per_question_scores.jsonl")))
        if set(samples) != set(idscores):
            raise ValueError(f"Scores and responses came from different partitions: {path}")
        keep = {}
        for index, sc in idscores.items():
            oid = sc["original_doc_id"]
            if oid not in reference:
                continue
            if oid in selected:
                raise ValueError(f"Overlapping MAS sample sources: original_doc_id={oid}")
            row, (split, split_trace) = samples[index], reference[oid]
            assert row["doc"]["question_id"] == sc["question_id"] == split["doc"]["question_id"]
            assert row["doc"]["question"] == split["doc"]["question"] and row["doc"]["answers"] == split["doc"]["answers"]
            assert row["doc"]["flickr_original_url"] == split["doc"]["flickr_original_url"]
            assert row["arguments"][3:] == split["arguments"][3:] == ["textvqa_val","validation"]
            assert row["resps"][0] == row["filtered_resps"] and abs(row["exact_match"]-sc["score"]) < 1e-9
            if rescore:
                rescore(oid,row)
            protocol = {k:row["arguments"][1].get(k) for k in ("temperature","top_p","num_beams","max_new_tokens")}
            configs_match += all(k in row["arguments"][1] and split_trace["generation"][k] == v for k,v in protocol.items())
            selected[oid] = (sc["score"], row["arguments"][0] == split["arguments"][0])
            saved[oid] = (path.parent.name, index, row["filtered_resps"][0])
            keep[index] = oid
        trace = sibling("token_trace.jsonl")
        if trace.is_file() and keep:
            for line in records(trace):
                if line["doc_id"] in keep:
                    oid = keep[line["doc_id"]]
                    if oid in witnesses:
                        raise ValueError(f"Duplicate MAS trace at original row {oid}")
                    _, sq = reference[oid]
                    witnesses[oid] = trace_witness(line,sq,saved[oid][2],decode)
    overlay_metadata = None
    if overlay:
        source, provenance = [Path(p) for p in overlay]
        manifests = {r["trace"]:r for r in read(provenance)}
        seen = set()
        used_files = set()
        for line in records(source):
            oid = line["original_doc_id"]
            dirname,index,response = saved[oid]
            assert oid not in seen and line["source_trace"] in manifests
            assert line["doc_id"] == line["source_doc_id"] == index
            assert Path(line["source_trace"]).parent.name == dirname
            _,sq = reference[oid]
            witness = trace_witness(line,sq,response,decode)
            assert oid not in witnesses or witnesses[oid] == witness
            witnesses[oid] = witness
            seen.add(oid)
            used_files.add(line["source_trace"])
        assert seen == set(ids) and used_files == set(manifests)
        overlay_metadata = {"trace_file":str(source),"rows":len(seen),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                            "original_partition_provenance":list(manifests.values())}
    missing = set(ids) - set(selected)
    if missing:
        raise ValueError(f"Missing responses for {len(missing)} of 128 original IDs; first ten: {sorted(missing)[:10]}")
    checks = {"unique_original_ids":len(selected), "matching_gold_question_ids_questions_and_references":len(selected),
              "identical_prompt_strings":sum(identical for _,identical in selected.values()),
              "matching_MAS_request_and_SplitQ_actual_temperature_top_p_beams_max_new_tokens":configs_match,
              "MAS_token_trace_available":len(witnesses),
              "matching_input_ids_tensor_digests":sum(v["tokens"] for v in witnesses.values()),
              "matching_eos_ids":sum(v["eos"] for v in witnesses.values()),
              "matching_use_cache":sum(v["cache"] for v in witnesses.values()),
              "matching_response_after_common_decode_and_ASSISTANT_cut":sum(v.get("postprocess",False) for v in witnesses.values()) if decode else None,
              "all_input_hash_mismatch_original_doc_ids":[oid for oid,v in witnesses.items() if not v["tokens"]],
              "source_samples":list(map(str,paths)), "sparse_trace_source":overlay_metadata}
    return np.array([selected[oid][0] for oid in ids], dtype=float), checks


def contrast(splitq_scores, mas_scores, images, family_size):
    delta = splitq_scores - mas_scores
    _, group = np.unique(images, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=delta)
    rng = np.random.default_rng(2)
    draws = rng.integers(0, len(counts), (20000, len(counts)))
    values = 100*sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    tail = .025 / family_size
    return {"delta_pp":round(float(np.mean(delta)*100),8),
            "image_paired_bootstrap_95ci_pp":np.quantile(values,[.025,.975]).tolist(),
            "bonferroni_image_paired_percentile_ci_pp":np.quantile(values,[tail,1-tail]).tolist(),
            "wins_ties_losses": [int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())]}


def canonical_rescore(root, plan):
    import pyarrow.parquet as pq
    from audit_native_splitq_group64 import load_scorers
    scorers, files = load_scorers(root / ".deps/lmms_eval/tasks")
    score = scorers["textvqa_process_results"]
    columns = ["question_id", "question", "answers", "image_id", "flickr_original_url"]
    docs = []
    parts = sorted((root / "data/textvqa-val").glob("validation-*-of-00003.parquet"))
    assert len(parts) == 3
    for part in parts:
        docs.extend(pq.read_table(part,columns=columns).to_pylist())
    assert len(docs) == 5000
    ids = plan["original_doc_ids"]
    assert len({docs[oid]["image_id"] for oid in ids}) == 128
    for i, oid in enumerate(ids):
        row = docs[oid]
        assert row["question_id"] == plan["question_ids"][i]
        assert hashlib.sha256(row["flickr_original_url"].encode()).hexdigest() == plan["image_ids"][i]

    def rescore(oid,row):
        canonical = docs[oid]
        assert row["doc"]["question"] == canonical["question"]
        assert row["doc"]["flickr_original_url"] == canonical["flickr_original_url"]
        result = score(copy.deepcopy(canonical), row["filtered_resps"])
        assert result["submission"] == row["submission"]
        assert abs(result["exact_match"]-row["exact_match"]) < 1e-9
    return rescore, {"parquets":list(map(str,parts)), "scorers":{k:files[k] for k in ("EvalAIAnswerProcessor","textvqa_process_results")},
                     "unique_parquet_image_ids":128, "original_question_image_pairs_verified":128}


def budget_report(root, bridge):
    from audit_native_splitq_group64 import budget
    archive = root / "results/server-author"
    fixed = archive / "20261202固定预算实验"
    data = budget(root, archive / "20261203阶段结果", fixed)
    methods = data["methods"]
    orig = methods["native_splitq"]
    uniform_source = fixed / "CMC-rank05-part0/budget-run.json"
    uniform = read(uniform_source)
    assert uniform["cmc_bf16_bytes"] == methods["fitted_rank05"]["CMC_BF16_bytes"]
    assert uniform["scales_per_token"] == methods["fitted_rank05"]["dynamic_scales_per_token"]
    done = read(bridge / "isolated-w4a4/intervention-done.json")
    b = read(fixed / "SplitQ/评测/logical-decoder-budget.json")
    assert read(bridge / "registered.json")["source_checkpoint_sha256"] == b["splitq_checkpoint_sha256"]
    assert done["isolated_parameters"] == orig["W8_isolated_weight_values"] and done["main_parameters"] == orig["W4_weight_values"]
    assert done["floating_auxiliaries"] == "Original CWS/MAC unchanged"
    bits = done["logical_decoder_weight_bits"]
    assert bits == 4 * orig["decoder_weight_values"] and not bits % 8
    main = bits // 8
    cws, mac = orig["CWS_factor_bytes_BF16"], orig["MAC_factor_bytes_BF16"]
    combo = {"main_logical_bytes":main, "CWS_BF16_bytes":cws,"MAC_BF16_bytes":mac,"CMC_BF16_bytes":0,
             "main_and_factors_bytes":main+cws+mac,"isolated_distinct_parameter_count":done["isolated_parameters"],
             "isolated_additional_bits_over_W4":0, "effective_W_bits_before_factors":done["effective_decoder_weight_bits"],
             "inherited_calibration":orig["calibration"]}
    arms = {"SplitQ post-calibration isolated 4/4":combo}
    for method, control in [("MAS uniform .2","uniform_rank02"),("MAS fitted .05","fitted_rank05"),
                            ("MAS uniform .05","fitted_rank05")]:
        arm = methods[control]
        assert arm["main_logical_packed_weight_bytes"] == main
        arms[method] = {"main_logical_bytes":main,"CMC_BF16_bytes":arm["CMC_BF16_bytes"],"CWS_BF16_bytes":0,
                        "MAC_BF16_bytes":0,"main_and_factors_bytes":main+arm["CMC_BF16_bytes"],
                        "extra_permutation_and_inverse_bytes":arm["permutation_plus_inverse_runtime_bytes"],
                        "dynamic_scales_per_token":arm["dynamic_scales_per_token"],
                        "inherited_calibration":arm["calibration"]}
    return {"arms":arms, "sources":data["source_files"]+[str(uniform_source),str(bridge/"isolated-w4a4/intervention-done.json")],
            "exclusions":data["scope"], "measurement":"Theoretical common decoder width and original BF16 factors. No actual packed model or measured matched runtime."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-root", required=True, type=Path)
    parser.add_argument("--mas", action="append", nargs="+", required=True,
                        metavar="LABEL_OR_PATH", help="LABEL followed by matching partition files/directories or quoted glob(s)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--study-root", type=Path, help="Archive root holding original parquet files, lmms-eval code and prior per-method budget manifests")
    parser.add_argument("--trace-overlay", nargs=3, action="append", default=[],
                        metavar=("LABEL","TRACE_JSONL","SOURCE_PROVENANCE_JSON"),
                        help="Optional exact 128-row dump preserving original ID, source partition, source local ID and token trace")
    args = parser.parse_args()
    overlays = {label:(source,provenance) for label,source,provenance in args.trace_overlay}
    assert len(overlays) == len(args.trace_overlay) and set(overlays) <= {group[0] for group in args.mas}
    plan, reference, sq = splitq(args.bridge_root)
    family = len(args.mas)
    report = {"dataset":"TextVQA validation", "n":len(sq), "unique_images":len(set(plan["image_ids"])),
              "plan_sha256":hashlib.sha256((args.bridge_root / "plan.json").read_bytes()).hexdigest(),
              "source_plan_sha256":plan["source_plan_sha256"], "scores_pp":{"isolated-w4a4":float(sq.mean()*100)},
              "splitq44_minus_mas":{}, "alignment":{}, "per_question":[],
              "scope":"Scores are archived lmms_eval exact_match on matched original validation question IDs and identical reference answers. SplitQ keeps its trained CWS/MAC branches.",
              "uncertainty":{"method":"Paired image cluster percentile bootstrap with identical resamples across methods",
                             "replicates":20000,"generator":"numpy.default_rng","seed":2,"family_size":family,
                             "bonferroni_marginal_confidence":1-.05/family,"nominal_familywise_confidence":.95},
              "sampling":{"seed":plan["seed"],"eligible_image_urls":plan["eligible_image_urls"],
                          "sampling_uses_predictions_or_scores":plan["sampling_uses_predictions_or_scores"],
                          "excluded_hardware_long_question_ids_as_recorded":plan["excluded_hardware_long_question_ids"],
                          "scope":plan["scope"]},
              "tensor_provenance":"Only input_ids can be rehashed from MAS saved token IDs. MAS traces lack pixel_values, image_grid_thw, and attention_mask hashes; equality across implementations for these tensors remains unverified. MAS generation_config snapshots may omit task overrides."}
    methods = {"isolated-w4a4":sq}
    rescore = None
    decode = None
    if args.study_root:
        from tokenizers import Tokenizer
        tok_path = args.study_root / "models/Qwen2.5-VL-3B-Instruct/tokenizer.json"
        tok = Tokenizer.from_file(str(tok_path))
        def decode(ids):
            return tok.decode(ids,skip_special_tokens=True).split("ASSISTANT:",1)[0]
        rescore, report["common_rescore"] = canonical_rescore(args.study_root,plan)
        report["common_rescore"]["tokenizer_sha256"] = hashlib.sha256(tok_path.read_bytes()).hexdigest()
        report["common_rescore"]["splitq_matching_common_decode_and_ASSISTANT_cut"] = sum(
            decode(tr["output_ids"]) == row["filtered_resps"][0] for row,tr in reference.values())
        report["decoder_bytes"] = budget_report(args.study_root,args.bridge_root)
        for oid,(row,_) in reference.items():
            rescore(oid,row)
    for label,*sources in args.mas:
        if not sources or label in methods:
            parser.error("Each --mas needs a unique label and at least one partition path")
        values, checks = mas(sources,plan,reference,rescore,decode,overlays.get(label))
        methods[label] = values
        report["scores_pp"][label] = float(values.mean()*100)
        report["splitq44_minus_mas"][label] = contrast(sq,values,plan["image_ids"],family)
        report["alignment"][label] = checks
    if rescore:
        report["common_rescore"]["exact_matches_with_archived_scores_by_method"] = {label:len(sq) for label in methods}
    for i,oid in enumerate(plan["original_doc_ids"]):
        report["per_question"].append({"original_doc_id":oid,"question_id":plan["question_ids"][i],
                "image_id":plan["image_ids"][i],"scores":{name:float(v[i]) for name,v in methods.items()}})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary = args.output.with_suffix(".writing")
    temporary.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({k:report[k] for k in ("scores_pp","splitq44_minus_mas","alignment")},ensure_ascii=False))


if __name__ == "__main__":
    main()
