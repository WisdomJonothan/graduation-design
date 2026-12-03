"""Audit the matched DocVQA comparison using original source-document clusters."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_budget_pilot import paired, read_jsonl


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    plan = read(args.work / "data/plan.json")
    docs, group = np.unique(plan["source_documents"], return_inverse=True)
    stats = {}
    vectors = {}
    reference = None
    match = None
    invariants = ("dataset", "mode", "rank_ratio", "cmc_bf16_bytes", "scales_per_token", "smoothing_sha256",
                  "mapping_sha256", "cmc", "max_new_tokens", "dtype", "eos_bias")
    for arm in ("group64-text", "group64-modal"):
        source = args.work / arm
        assert read(source / "holdout_manifest.json") == plan
        assert not read_jsonl(source / "failures.jsonl")
        run = read(source / "done.json")
        assert run["method"] == arm and run["scales_per_token"] == 13104 and run["max_new_tokens"] == 32
        protocol = {key: run[key] for key in invariants}
        if match is None:
            match = protocol
        assert match == protocol
        traces = sorted(read_jsonl(source / "token_trace.jsonl"), key=lambda r: r["doc_id"])
        assert [r["question_id"] for r in traces] == plan["question_ids"]
        prompts = [r["prompt_sha256"] for r in traces]
        if reference is None:
            reference = prompts
        assert reference == prompts
        samples = sorted(read(source / "samples.json")["docvqa_val"], key=lambda r: r["doc_id"])
        assert [r["doc"]["questionId"] for r in samples] == plan["question_ids"]
        sc = np.array([r["anls"] for r in samples])
        assert np.isclose(sc.mean(), read(source / "summary.json")["results"]["docvqa_val"]["anls,none"])
        length = np.array([r["likelihood"]["length"] for r in traces])
        teacher = np.array([r["likelihood"]["mean_answer_nll"] for r in traces])
        first = np.array([r["likelihood"]["first_token_nll"] for r in traces])
        vectors[arm] = (sc, length, teacher, first)
        stats[arm] = {"official_anls_100": float(sc.mean()*100), "mean_content_nll_nats": float(teacher.mean()),
                      "mean_first_token_nll_nats": float(first.mean())}
    baseline, variant = (vectors[key] for key in ("group64-text", "group64-modal"))
    assert np.array_equal(baseline[1], variant[1])
    delta = paired(variant[0], baseline[0], group, len(docs))
    delta["document_bootstrap_95ci_pp"] = delta.pop("image_bootstrap_95ci_pp")
    teacher = paired(variant[2], baseline[2], group, len(docs))
    summary = {"scope": "Frozen DocVQA page sample; matched by question and clustered by source document",
               "questions": len(plan["question_ids"]), "source_documents": len(docs), "scores": stats,
               "modal_minus_text_anls_pp": delta,
               "modal_minus_text_answer_token_nll": {
                   "gain_nats": teacher["gain_pp"] / 100,
                   "document_bootstrap_95ci_nats": [v / 100 for v in teacher["image_bootstrap_95ci_pp"]],
               }, "protocol": match}
    with (args.work / "docvqa-paired.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
