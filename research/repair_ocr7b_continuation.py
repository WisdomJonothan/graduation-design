"""Finish the remaining 7B OCRBench repairs with streamed decoder weights."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import types

import torch

from repair_ocr7b import content_hash, install_cmc_offload, read_lines, subset


def stream_decoder_weights(model, count):
    from quantize.int_linear import QuantLinear

    layers = model.model.language_model.layers
    assert len(layers) == 28 and 0 < count <= len(layers)
    handles = []

    def stream_one(module):
        host = module.q_weight.cpu()
        module.q_weight = None

        def load(mod, args):
            if mod.rotation_mode == "quant":
                mod.q_weight = host.to(args[0].device)

        def unload(mod, args, out):
            mod.q_weight = None

        return (module.register_forward_pre_hook(load),
                module.register_forward_hook(unload, always_call=True))

    for layer in layers[len(layers)-count:]:
        projections = [m for m in layer.modules() if isinstance(m, QuantLinear)]
        assert len(projections) == 7
        for module in projections:
            handles.extend(stream_one(module))
    return handles


def sections(folder):
    return {
        "predictions.jsonl": read_lines(folder / "predictions.jsonl"),
        "token_trace.jsonl": read_lines(folder / "token_trace.jsonl"),
        "samples.json": json.loads((folder / "samples.json").read_text())["ocrbench"],
    }


def read_trial(folder, manifest, canonical):
    ids = json.loads(manifest.read_text())["original_doc_ids"]
    assert ids[0] == 0 and len(ids) == len(set(ids))
    source = sections(folder)
    mapped = {key: {ids[row["doc_id"]]: {**row, "doc_id": ids[row["doc_id"]]} for row in rows}
              for key, rows in source.items()}
    assert set(mapped["predictions.jsonl"]) == set(ids) == set(mapped["samples.json"])
    assert mapped["predictions.jsonl"][0]["prediction"] == canonical["predictions.jsonl"][0]["prediction"]
    assert mapped["token_trace.jsonl"][0]["output_ids"] == canonical["token_trace.jsonl"][0]["output_ids"]
    assert all(row["doc"] == canonical["samples.json"][idx]["doc"]
               for idx, row in mapped["samples.json"].items())
    return {idx: {key: value[idx] for key, value in mapped.items()} for idx in ids if idx
            and mapped["predictions.jsonl"][idx]["failure"] is None}


def continue_retry(work, project, dest, data, plan, offload):
    os.environ["STUDY_QUESTION_PLAN"] = str(plan)
    source = project / "ocr_full_candidate.py"
    code = source.read_text()
    replace = {'data=ROOT/"data/ocrbench-test.parquet"': "data=subset_data",
               '==list(range(1000))': '==list(range(subset_n))'}
    for a, b in replace.items():
        assert code.count(a) == 1
        code = code.replace(a, b)
    count = len(json.loads(plan.read_text())["original_doc_ids"])
    sys.path[:0] = [str(project), str(project / "author/masquant"), str(work / "bound7")]
    scope = {"__file__": str(source), "__name__": "_ocrbench_continue_retry", "subset_data": data, "subset_n": count}
    exec(compile(code, str(source), "exec"), scope)
    bridge = types.ModuleType("textvqa_by_manifest")

    def evaluate(model_path, model, result, unused_limit):
        factor_hooks = install_cmc_offload(model)
        weight_hooks = stream_decoder_weights(model, offload)
        torch.cuda.empty_cache()
        try:
            return scope["evaluate_model"](model_path, model, result)
        finally:
            for handle in factor_hooks + weight_hooks:
                handle.remove()

    bridge.evaluate_model = evaluate
    sys.modules["textvqa_by_manifest"] = bridge
    source = work / "bound7/rotation_bounded.py"
    sys.argv = [str(source), "eval", "--root", str(project), "--scales", str(work / "bound7/mas_parameters.pth"),
                "--white", str(work / "white.pt"), "--work", str(work / "bound7"), "--output", str(dest)]
    runpy.run_path(str(source), run_name="__main__")


def finalize(work, original, canonical, repairs, annotation):
    assert set(repairs) == {idx for idx, row in canonical["predictions.jsonl"].items() if row["failure"] is not None}
    dest = work / "bound7-ocr1000-complete"
    dest.mkdir(exist_ok=False)
    score = []
    for name, baseline in canonical.items():
        rows = {**baseline, **{idx: patch[name] for idx, patch in repairs.items()}}
        order = [rows[i] for i in range(1000)]
        if name == "samples.json":
            score = [r["ocrbench_accuracy"]["score"] for r in order]
            (dest / name).write_text(json.dumps({"ocrbench": order}, ensure_ascii=False))
        else:
            with (dest / name).open("w", encoding="utf-8") as file:
                for row in order:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = json.loads((original / "summary.json").read_text())
    score_pct = sum(score) / 10
    audit = {"count": len(score), "initial_score_pct": 100 * summary["results"]["ocrbench"]["ocrbench_accuracy,none"],
             "repaired_score_pct": score_pct, "repaired_questions": sorted(repairs),
             "original_summary_sha256": content_hash(original / "summary.json"),
             "consistency_probe": "Exact original answer and output token IDs on question 0 in all attempts",
             "stages": annotation,
             "runtime_scope": "Matched accuracy after CPU-staging storage; runtime across stages is heterogeneous."}
    summary["results"]["ocrbench"]["ocrbench_accuracy,none"] = score_pct / 100
    summary["matched_retry"] = audit
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    (dest / "failures.jsonl").touch(exist_ok=False)
    (dest / "retry-audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--round", type=int, choices=(2, 3), required=True)
    args = parser.parse_args()
    work, project = args.work.resolve(), args.project.resolve()
    original = work / "bound7-ocr1000"
    old = sections(original)
    canonical = {key: {row["doc_id"]: row for row in data} for key, data in old.items()}
    total_failures = {idx for idx, row in canonical["predictions.jsonl"].items() if row["failure"] is not None}
    assert len(canonical["predictions.jsonl"]) == 1000 and 0 not in total_failures
    repairs, annotation = {}, []
    for idx in range(1, args.round):
        suffix = "" if idx == 1 else str(idx)
        before = read_trial(work / f"bound7-ocr1000-retry{suffix}",
                            work / f"ocrbench-retry{suffix}-plan.json", canonical)
        assert set(before) <= total_failures
        repairs.update(before)
        annotation.append({"round": idx, "validated_questions": len(before)})
    pending = total_failures - repairs.keys()
    if pending:
        redo = [0, *sorted(pending)]
        stage = f"ocrbench-retry{args.round}"
        plan, data = work / f"{stage}-plan.json", work / f"{stage}-input.parquet"
        dest = work / f"bound7-ocr1000-retry{args.round}"
        assert not dest.exists()
        plan.write_text(json.dumps({"original_doc_ids": redo, "scope": "Remaining failed items plus question 0"}))
        subset(project / "data/ocrbench-test.parquet", data, redo)
        offload = 16 if args.round == 2 else 28
        continue_retry(work, project, dest, data, plan, offload)
        recovered = read_trial(dest, plan, canonical)
        repairs.update(recovered)
        annotation.append({"round": args.round, "offloaded_decoder_layers": offload,
                           "validated_questions": len(recovered)})
    if set(repairs) != total_failures:
        missing = sorted(total_failures - repairs.keys())
        print("Unresolved questions:", missing, flush=True)
        raise SystemExit(21)
    finalize(work, original, canonical, repairs, annotation)


if __name__ == "__main__":
    main()
