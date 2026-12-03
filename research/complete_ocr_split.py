"""Finish the same pooled OCRBench run using an independently scheduled tail."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time
import types

from queue_full_budget import PROJECT, WORK, atomic_json, read, validate


STAGE = Path(__file__).resolve().parent
LABEL = "full-pooled-ocrbench"
CONTROL = WORK / "full-modality_equal-ocrbench.try1"
PRIMARY = WORK / f"{LABEL}.try1"
TAIL = STAGE / "tail-eval"
CUT = 750
MATCHED_IDS = [0, *range(CUT, 1000)]
MIDDLE_CUT = 700


def segment(name):
    if name == "tail":
        return TAIL, MATCHED_IDS
    return STAGE / "middle-eval", [0, *range(MIDDLE_CUT, CUT)]


def rows(path):
    values = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["doc_id"] in values:
                raise ValueError(f"Duplicate OCR row in {path}")
            values[row["doc_id"]] = row
    return values


def scorer():
    source = PROJECT / "评测源码/lmms_eval/tasks/ocrbench/utils.py"
    spec = importlib.util.spec_from_file_location("frozen_ocrbench_utils", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ocrbench_process_results


def prepare(name):
    import pyarrow as pa
    import pyarrow.parquet as pq

    full_data = PROJECT / "data/ocrbench-test.parquet"
    reader = pq.ParquetFile(full_data)
    assert reader.metadata.num_rows == 1000
    _, requested = segment(name)
    data, offset = [], 0
    for batch in reader.iter_batches(batch_size=12):
        local = [i - offset for i in requested if offset <= i < offset + len(batch)]
        if local:
            data.append(pa.Table.from_batches([batch.take(pa.array(local, type=pa.int64()))]))
        offset += len(batch)
    result = pa.concat_tables(data)
    assert len(result) == len(requested)
    target = STAGE / f"{name}-sentinel.parquet"
    if target.exists():
        raise FileExistsError(target)
    pq.write_table(result, target)
    with target.open("rb") as handle:
        subset_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    spec = {"original_doc_ids": requested, "cut": requested[1], "source": str(full_data), "subset_sha256": subset_hash}
    atomic_json(STAGE / f"{name}-plan.json", spec)
    check = scorer()
    samples = read(CONTROL / "samples.json")["ocrbench"]
    known = rows(CONTROL / "predictions.jsonl")
    assert len(samples) == len(known) == 1000
    for row in samples:
        prediction = known[row["doc_id"]]["prediction"]
        assert row["filtered_resps"] == [prediction]
        assert check(row["doc"], [prediction])["ocrbench_accuracy"] == row["ocrbench_accuracy"]
    print(f"All 1,000 official scores reproduced exactly; frozen {name} data is ready.", flush=True)


def evaluate(cap, name):
    output, requested = segment(name)
    spec = read(STAGE / f"{name}-plan.json")
    data = STAGE / f"{name}-sentinel.parquet"
    assert spec["original_doc_ids"] == requested
    with data.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == spec["subset_sha256"]
    sys.path[:0] = [str(PROJECT), str(PROJECT / "author/masquant"), str(WORK)]
    source = PROJECT / "ocr_full_candidate.py"
    replacements = {'data=ROOT/"data/ocrbench-test.parquet"': "data=subset_data",
                    "==list(range(1000))": "==list(range(subset_count))"}
    code = source.read_text()
    for a,b in replacements.items():
        assert code.count(a) == 1
        code = code.replace(a,b,1)
    bridge = types.ModuleType("ocr_full_candidate")
    bridge.__dict__.update(subset_data=data, subset_count=len(requested))
    exec(compile(code, str(source), "exec"), bridge.__dict__)
    sys.modules["ocr_full_candidate"] = bridge
    evaluator = WORK / "eval_budget_frozen.py"
    sys.argv = [str(evaluator), "--work", str(WORK), "--method", "pooled", "--fit-dir", "fit-population",
                "--dataset", "ocrbench", "--output", str(output), "--fast-decode", "--gpu-cap-mib", str(cap)]
    runpy.run_path(str(evaluator), run_name="__main__")


def dump_rows(path, vectors):
    with path.open("x", encoding="utf-8") as stream:
        for row in vectors:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_segment(name, initial, baseline, trace):
    folder, ids = segment(name)
    outcomes = read(folder / "done.json")
    invariants = ("method", "dataset", "mode", "fit", "scales_per_token", "width_map_sha256", "smoothing_sha256",
                  "mapping_sha256", "cmc", "rank_ratio", "cmc_bf16_bytes", "dtype", "eos_bias", "max_new_tokens")
    assert all(initial[k] == outcomes[k] for k in invariants)
    assert not outcomes["failures"]
    samples = {r["doc_id"]:r for r in read(folder / "samples.json")["ocrbench"]}
    predictions = rows(folder / "predictions.jsonl")
    tokens = rows(folder / "token_trace.jsonl")
    assert set(predictions) == set(tokens) == set(samples) == set(range(len(ids)))
    assert baseline[0]["prediction"] == predictions[0]["prediction"]
    assert trace[0]["output_ids"] == tokens[0]["output_ids"]
    return {idx:(predictions[j], tokens[j], samples[j]) for j, idx in enumerate(ids) if j != 0}


def merge():
    marker = WORK / f"{LABEL}.done"
    initial = read(PRIMARY / "budget-run.json")
    known = {r["doc_id"]:r for r in read(CONTROL / "samples.json")["ocrbench"]}
    cut = CUT
    use_middle = False
    while not marker.exists():
        if (WORK / f"{LABEL}.failed").exists():
            raise RuntimeError("The original prefix requires repair")
        baseline = rows(PRIMARY / "predictions.jsonl")
        n = len(baseline)
        use_middle = (segment("middle")[0] / "done.json").exists()
        cut = MIDDLE_CUT if use_middle else CUT
        if n >= cut:
            break
        time.sleep(25)
    if marker.exists() or n >= 980:
        print("The primary attempt is complete or near completion; retain it.", flush=True)
        return
    trace = rows(PRIMARY / "token_trace.jsonl")
    assert set(range(cut)).issubset(trace) and set(range(cut)).issubset(baseline)
    assert all(baseline[i]["failure"] is None for i in range(cut))
    names = ("middle", "tail") if use_middle else ("tail",)
    resumed = {}
    for name in names:
        resumed.update(read_segment(name, initial, baseline, trace))
    assert set(resumed) == set(range(cut, 1000))
    check = scorer()
    merged, predictions, tokens = [], [], []
    for idx in range(1000):
        if idx < cut:
            prediction, token = baseline[idx], trace[idx]
            row = dict(known[idx])
        else:
            prediction, token, sample = resumed[idx]
            row = dict(sample)
            assert row["doc"] == known[idx]["doc"]
        assert prediction["failure"] is None
        result = prediction["prediction"]
        row.update(doc_id=idx, resps=[[result]], filtered_resps=[result], **check(row["doc"], [result]))
        row["arguments"] = list(row["arguments"])
        row["arguments"][2] = idx
        merged.append(row)
        predictions.append({**prediction, "doc_id": idx})
        tokens.append({**token, "doc_id": idx})
    finish = STAGE / "merged"
    finish.mkdir(exist_ok=False)
    for name, data in (("predictions", predictions), ("token_trace", tokens)):
        dump_rows(finish / f"{name}.jsonl", data)
    (finish / "failures.jsonl").touch(exist_ok=False)
    atomic_json(finish / "samples.json", {"ocrbench": merged})
    score = sum(r["ocrbench_accuracy"]["score"] for r in merged) / 1000
    summary = read(CONTROL / "summary.json")
    summary["results"]["ocrbench"]["ocrbench_accuracy,none"] = score
    provenance = {"primary_path": str(PRIMARY), "resumed_paths": [str(segment(name)[0]) for name in names], "cut": cut,
                  "sentinel_exact_token_match": True, "scope": "Accuracy joined from concurrent partitions"}
    summary["matched_execution"] = provenance
    atomic_json(finish / "summary.json", summary)
    combined_metadata = {**initial, "matched_execution": provenance, "failures": 0, "peak_reserved_mib": None,
                         "seconds": time.time() - (PRIMARY / "budget-run.json").stat().st_mtime}
    atomic_json(finish / "done.json", combined_metadata)
    entry = next(r for r in read(WORK / "full-registered.json")["tasks"] if r["label"]==LABEL)
    validate(finish, entry)
    if marker.exists():
        return
    atomic_json(marker, {"path": str(finish), "run": combined_metadata})
    print(f"Joined and validated all 1,000 pooled OCRBench questions. Score = {100*score:.2f}", flush=True)
    for child in Path("/proc").iterdir():
        if not child.name.isdigit():
            continue
        try:
            if child.stat().st_uid != os.getuid():
                continue
            args = (child / "cmdline").read_bytes().split(b"\x00")
            if str(PRIMARY).encode() in args and str(WORK / "eval_budget_frozen.py").encode() in args:
                os.kill(int(child.name), signal.SIGTERM)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "eval", "merge"))
    parser.add_argument("--cap", type=int)
    parser.add_argument("--segment", choices=("tail", "middle"), default="tail")
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.segment)
    elif args.operation == "eval":
        evaluate(args.cap, args.segment)
    else:
        merge()


if __name__ == "__main__":
    main()
