"""Retry only failed 7B OCRBench items with visual CMC factors staged on the host."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import types

import pyarrow as pa
import pyarrow.parquet as pq
import torch


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def content_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def subset(data, target, original_ids):
    source = pq.ParquetFile(data)
    wanted = set(original_ids)
    batch_start = 0
    batches = []
    for batch in source.iter_batches(batch_size=8):
        end = batch_start + batch.num_rows
        indices = [i-batch_start for i in original_ids if batch_start <= i < end]
        if indices:
            batches.append(batch.take(pa.array(indices, type=pa.int64())))
        batch_start = end
    values = pa.Table.from_batches(batches, schema=source.schema_arrow)
    assert values.num_rows == len(wanted)
    pq.write_table(values, target)


def install_cmc_offload(model):
    from quantize.int_linear import QuantLinear

    def stage_one(module):
        host = module.Lv.cpu(), module.Rv.cpu()
        module.Lv = module.Rv = None

        def stage(mod, args, kwargs):
            features = args[0]
            mask = kwargs.get("multi_modal_mask", args[1] if len(args) > 1 else None)
            if mod.rotation_mode == "quant" and features.shape[1] != 1 and mask is not None and mask[1] is not None:
                mod.Lv, mod.Rv = (factor.to(features.device, non_blocking=False) for factor in host)

        def release(mod, args, output):
            mod.Lv = mod.Rv = None

        return (module.register_forward_pre_hook(stage, with_kwargs=True),
                module.register_forward_hook(release, always_call=True))

    modules = [m for m in model.modules() if isinstance(m, QuantLinear) and m.Lv is not None]
    assert len(modules) == 168
    return [handle for module in modules for handle in stage_one(module)]


def combine(primary, retry, output, redo):
    allowed = set(redo)
    if read_lines(retry / "failures.jsonl"):
        raise RuntimeError("Some retries remain unresolved; preserve both attempts on disk")
    records = {}
    for file in ("predictions.jsonl", "token_trace.jsonl", "samples.json"):
        if file == "samples.json":
            read = lambda path: json.loads(path.read_text())["ocrbench"]
        else:
            read = read_lines
        original = {r["doc_id"]: r for r in read(primary/file)}
        updated = {redo[r["doc_id"]]: {**r, "doc_id": redo[r["doc_id"]]} for r in read(retry/file)}
        assert set(updated) == allowed
        if file == "predictions.jsonl":
            assert updated[0]["prediction"] == original[0]["prediction"]
        if file == "token_trace.jsonl":
            assert updated[0]["output_ids"] == original[0]["output_ids"]
        if file == "samples.json":
            assert updated[0]["ocrbench_accuracy"]["score"] == original[0]["ocrbench_accuracy"]["score"]
            assert all(updated[i]["doc"] == original[i]["doc"] for i in redo)
        original.update({i: row for i, row in updated.items() if i})
        assert set(original) == set(range(1000))
        records[file] = [original[i] for i in range(1000)]
    assert all(row["failure"] is None for row in records["predictions.jsonl"])
    summary = json.loads((primary / "summary.json").read_text())
    initial_score = summary["results"]["ocrbench"]["ocrbench_accuracy,none"]
    final_score = sum(row["ocrbench_accuracy"]["score"] for row in records["samples.json"]) / 1000
    summary["results"]["ocrbench"]["ocrbench_accuracy,none"] = final_score
    information = {"count": 1000, "initial_score_pct": initial_score*100, "updated_score_pct": final_score*100,
                   "initial_failure_ids": redo[1:], "checkpoint": str(primary),
                   "original_summary_sha256": content_hash(primary / "summary.json"),
                   "retry": str(retry), "consistency_probe": "Original question 0: exact output IDs and answer",
                   "change": "Stage the original BF16 CMC factors on CPU and transfer each only for its GPU projection."}
    summary["matched_retry"] = information
    output.mkdir(exist_ok=False)
    for name, rows in records.items():
        path = output / name
        if name.endswith(".jsonl"):
            with path.open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            path.write_text(json.dumps({"ocrbench": rows}, ensure_ascii=False))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "failures.jsonl").touch(exist_ok=False)
    (output / "retry-audit.json").write_text(json.dumps(information, indent=2))
    print(json.dumps(information, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    work, project = args.work.resolve(), args.project.resolve()
    full = work / "bound7-ocr1000"
    audit = json.loads((full / "bf16_equivalence.json").read_text())
    assert audit["passed"] and (full / "summary.json").is_file()
    fail = read_lines(full / "failures.jsonl")
    assert len(read_lines(full / "predictions.jsonl")) == 1000
    if not fail:
        print("1000 rows and zero failures; retry unnecessary", flush=True)
        return
    assert all(r["error"] == "OutOfMemoryError" for r in fail)
    redo = [0, *sorted({r["doc_id"] for r in fail})]
    assert len(redo) == len(set(redo))
    destination = work / "bound7-ocr1000-retry"
    if destination.exists():
        raise FileExistsError(destination)
    data = work / "ocrbench-retry-input.parquet"
    plan = work / "ocrbench-retry-plan.json"
    if not data.exists():
        subset(project / "data/ocrbench-test.parquet", data, redo)
    manifest = {"original_doc_ids": redo, "scope": "Original failure IDs plus image 0 for equivalence"}
    if plan.exists():
        assert json.loads(plan.read_text()) == manifest
    else:
        plan.write_text(json.dumps(manifest, indent=2))
    os.environ["STUDY_QUESTION_PLAN"] = str(plan)
    source = project / "ocr_full_candidate.py"
    code = source.read_text()
    a = 'data=ROOT/"data/ocrbench-test.parquet"'
    b = '==list(range(1000))'
    assert code.count(a) == code.count(b) == 1
    scope = {"__file__": str(source), "__name__": "_ocrbench_retry", "subset_data": data, "subset_n": len(redo)}
    sys.path[:0] = [str(project), str(project / "author/masquant"), str(work / "bound7")]
    exec(compile(code.replace(a, "data=subset_data").replace(b, "==list(range(subset_n))"),
                 str(source), "exec"), scope)
    bridge = types.ModuleType("textvqa_by_manifest")

    def evaluate(model_path, model, output, unused_limit):
        handles = install_cmc_offload(model)
        torch.cuda.empty_cache()
        try:
            return scope["evaluate_model"](model_path, model, output)
        finally:
            for handle in handles:
                handle.remove()

    bridge.evaluate_model = evaluate
    sys.modules["textvqa_by_manifest"] = bridge
    source = work / "bound7/rotation_bounded.py"
    sys.argv = [str(source), "eval", "--root", str(project), "--scales", str(work / "bound7/mas_parameters.pth"),
                "--white", str(work / "white.pt"), "--work", str(work / "bound7"), "--output", str(destination)]
    t = sys.argv[:]
    try:
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = t
    combine(full, destination, work / "bound7-ocr1000-complete", redo)


if __name__ == "__main__":
    main()

