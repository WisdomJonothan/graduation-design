"""Run and audit the frozen SplitQ isolated-4/4 intervention on both full tasks."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import NamedTuple, TextIO


STAGE = Path(__file__).resolve().parent
SOURCE = Path("/homeB/wujiaheng/masquant-splitq-stage-20261202")
BRIDGE = SOURCE.parent / "masquant-splitq-bridge128-20261203"
LOCKS = SOURCE.parent / "masquant-full-groups-20261201"
PROJECT = Path.home() / "masquant-repro"
PARTS = ["textvqa-0", "textvqa-1", "textvqa-2", "textvqa-3", "ocrbench", "textvqa-long"]
SCOPE = (
    "3B frozen native SplitQ 256 samples/15 epochs. Main W4A4 and isolated W4A4 "
    "after calibration, original floating CWS/MAC. Full 5000 TextVQA validation "
    "plus 1000 OCRBench test, including the five large images at original settings."
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fusion_digest(projections):
    return hashlib.sha256(
        json.dumps(projections, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check(test, message):
    if not test:
        raise ValueError(message)


def native_plans():
    # The native full run completed and includes all five giant images at original resolution.
    native = SOURCE / "author-eval-parallel"
    manifest = read(native / "report.json")
    check(manifest["counts"] == {"ocrbench": 1000, "textvqa_val": 5000}, "Native source incomplete")
    specs = {p: read(native / p / "partition.json") for p in PARTS}
    check(
        specs["ocrbench"]["original_doc_ids"] is None and specs["ocrbench"]["count"] == 1000,
        "Unexpected native OCR partition",
    )
    specs["ocrbench"]["original_doc_ids"] = list(range(1000))
    ids = [oid for p in PARTS if p != "ocrbench" for oid in specs[p]["original_doc_ids"]]
    check(sorted(ids) == list(range(5000)), "Missing/duplicated native TextVQA IDs")
    check(
        specs["textvqa-long"]["original_doc_ids"] == [787, 1681, 2145, 2157, 2158],
        "Native long set changed",
    )
    return specs


def gold128(bridge):
    paired = read(bridge / "isolation-paired.json")
    check(
        paired["native_endpoint_exact"] and paired["questions"] == paired["images"] == 128,
        "Independent 128 bridge must already have validated the native endpoint",
    )
    endpoint = read(bridge / "native-endpoint-check.json")
    check(
        all(endpoint[k] for k in ("all_raw_responses_exact", "official_scores_exact", "documents_exact"))
        and endpoint["questions"] == 128,
        "Native reference regression failed",
    )
    arm = bridge / "isolated-w4a4"
    plan = read(bridge / "plan.json")
    ids = plan["original_doc_ids"]
    traces = indexed(rows(arm / "token_trace.jsonl"), len(ids), "reference trace")
    samples = indexed(read(arm / "samples_textvqa_val.json"), len(ids), "reference samples")
    check(
        len(ids) == len(set(ids)) == 128 and not rows(arm / "failures.jsonl"),
        "Invalid reference IDs/failures",
    )
    check(
        round(100 * sum(row["exact_match"] for row in samples.values()) / 128, 8)
        == round(paired["scores"]["isolated-w4a4"], 8),
        "Reference 4/4 score drift",
    )
    ref = {}
    for i, oid in enumerate(ids):
        check(
            traces[i]["original_doc_id"] == oid
            and plan["question_ids"][i] == samples[i]["doc"]["question_id"],
            "Reference ID drift",
        )
        ref[oid] = (traces[i], samples[i])
    factors = read(arm / "fusion-audit.json")["projections"]
    check(len(factors) == 252, "Incomplete bridge fusion")
    return ref, factors


def registration(gates):
    checkpoint = read(SOURCE / "author-default-w4a4/manifest.json")
    digest = checkpoint["checkpoint"]["sha256"]
    check(
        checkpoint["complete"]
        and checkpoint["config"]["nsamples"] == 256
        and checkpoint["config"]["epochs"] == 15,
        "Checkpoint configuration changed",
    )
    check(
        read(BRIDGE / "registered.json")["source_checkpoint_sha256"]
        == digest
        == read(SOURCE / "author-eval-parallel/report.json")["checkpoint_sha256"],
        "Checkpoint mismatch across native and reference runs",
    )
    gold128(BRIDGE)
    sources = [
        STAGE / f
        for f in (
            "queue_splitq_all4_full.py",
            "eval_splitq_all4_full.py",
            "splitq_isolation_intervention.py",
        )
    ]
    baseline = SOURCE / "author-eval-parallel"
    sources += [
        SOURCE / "splitq_parallel_eval.py",
        SOURCE / "author-default-w4a4/manifest.json",
        baseline / "report.json",
    ]
    sources += [baseline / part / "partition.json" for part in PARTS]
    sources += [
        BRIDGE / f
        for f in (
            "plan.json",
            "registered.json",
            "native-endpoint-check.json",
            "isolation-paired.json",
            "isolated-w4a4/token_trace.jsonl",
            "isolated-w4a4/samples_textvqa_val.json",
            "isolated-w4a4/fusion-audit.json",
        )
    ]
    return {
        "scope": SCOPE,
        "checkpoint_sha256": digest,
        "parts": native_plans(),
        "required_completion_reports": gates,
        "source_sha256": {str(p): sha(p) for p in sources},
    }


def indexed(items, count, label):
    index = {row["doc_id"]: row for row in items}
    check(
        len(items) == count and set(index) == set(range(count)),
        f"{label}: duplicate or missing local ID",
    )
    return index


def attempts(part):
    return sorted(p for p in STAGE.glob(f"{part}.try[0-9][0-9][0-9]") if p.is_dir())


def completed(part):
    valid = [
        p / "results"
        for p in attempts(part)
        if (p / "results/partition.json").is_file()
        and (not (p / "process.json").exists() or read(p / "process.json")["returncode"] == 0)
    ]
    check(len(valid) <= 1, f"Multiple completed attempts for {part}; review before pooling")
    return valid[0] if valid else None


def audit(registered):
    ref, gold_factors = gold128(BRIDGE)
    matched = set()
    values = {"textvqa_val": {}, "ocrbench": {}}
    native = SOURCE / "author-eval-parallel"
    alldocs = {
        "textvqa_val": indexed(read(native / "samples_textvqa_val.json"), 5000, "native text"),
        "ocrbench": indexed(read(native / "ocrbench/samples_ocrbench.json"), 1000, "native OCR"),
    }
    fingerprints, runtime_fingerprints, sources = set(), set(), {}
    for part, spec in registered["parts"].items():
        out = completed(part)
        check(out is not None, f"Missing successful partition {part}")
        ids, task = spec["original_doc_ids"], spec["task"]
        count = len(ids)
        done = read(out / "partition.json")
        check(
            done["task"] == task and done["count"] == count and done["original_doc_ids"] == ids,
            f"{part}: plan drift",
        )
        check(done["main_WA_bits"] == done["isolated_WA_bits"] == [4, 4], f"{part}: bit widths changed")
        check(not rows(out / "failures.jsonl") and not done["failures"], f"{part}: contains failures")
        run = read(out / "run.json")
        check(
            done["checkpoint_sha256"] == run["checkpoint_sha256"] == registered["checkpoint_sha256"],
            f"{part}: wrong checkpoint",
        )
        factors = read(out / "fusion-audit.json")["projections"]
        fingerprint = fusion_digest(factors)
        check(
            done["fusion_sha256"] == fingerprint
            and len({row["projection_path"] for row in factors}) == len(factors) == 252,
            f"{part}: incomplete new fusion identity",
        )
        for old, new in zip(gold_factors, factors):
            check(
                all(new[k] == v for k, v in old.items()),
                f"{part}: 128 regression failed at {new['projection_path']}",
            )
        fingerprints.add(fingerprint)
        runtime = read(out / "runtime-weight-audit.json")
        runtime_sha = fusion_digest(runtime["projections"])
        check(
            len(runtime["projections"]) == 252
            and runtime["sha256"] == runtime_sha == done["runtime_weights_sha256"],
            f"{part}: incomplete or different forward-time weights",
        )
        runtime_fingerprints.add(runtime_sha)
        samples = indexed(read(out / f"samples_{task}.json"), count, part)
        scores = indexed(rows(out / "per_question_scores.jsonl"), count, part)
        traces = indexed(rows(out / "token_trace.jsonl"), count, part)
        preds = indexed(rows(out / "predictions.jsonl"), count, part)
        part_scores = []
        for i, oid in enumerate(ids):
            row, sc, tr, pr = samples[i], scores[i], traces[i], preds[i]
            check(
                sc["original_doc_id"] == tr["original_doc_id"] == pr["original_doc_id"] == oid,
                f"{part}: index mismatch at {oid}",
            )
            check(
                oid not in values[task] and pr.get("failure") is None,
                f"{part}: duplicate or failed {oid}",
            )
            check(
                [pr["prediction"]] == row["filtered_resps"] == row["resps"][0],
                f"{part}: prediction mismatch",
            )
            comp = alldocs[task][oid]
            check(
                comp["doc"] == row["doc"] and comp["arguments"][0] == row["arguments"][0],
                f"{part}: question drift at {oid}",
            )
            score = row["exact_match"] if task == "textvqa_val" else row["ocrbench_accuracy"]["score"]
            check(abs(sc["score"] - score) < 1e-9 and 0 <= score <= 1, f"{part} bad score at {oid}")
            check(
                set(tr["inputs"]) >= {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
                and bool(tr["output_ids"]),
                f"{part}: missing generation trace at {oid}",
            )
            native_score = (
                comp["exact_match"] if task == "textvqa_val" else comp["ocrbench_accuracy"]["score"]
            )
            value = {
                "part": part,
                "original_doc_id": oid,
                "prediction": pr["prediction"],
                "score": score,
                "native_score": native_score,
            }
            if task == "textvqa_val":
                value["question_id"] = row["doc"]["question_id"]
                check(sc["question_id"] == value["question_id"], f"{part}: wrong question_id {oid}")
                if oid in ref:
                    old_trace, old_row = ref[oid]
                    check(
                        row["doc"] == old_row["doc"]
                        and row["resps"] == old_row["resps"]
                        and row["exact_match"] == old_row["exact_match"],
                        f"Independent 4/4 score/response mismatch at {oid}",
                    )
                    check(
                        all(tr[k] == old_trace[k] for k in ("inputs", "generation", "output_ids")),
                        f"Independent 4/4 tensor/decode mismatch at {oid}",
                    )
                    matched.add(oid)
            values[task][oid] = value
            part_scores.append(score)
        metric = "exact_match,none" if task == "textvqa_val" else "ocrbench_accuracy,none"
        official = read(out / "metrics.json")["results"][task][metric]
        check(
            math.isclose(official, sum(part_scores) / count, abs_tol=1e-8),
            f"{part}: native metric mismatch",
        )
        sources[part] = {
            "dir": str(out),
            "samples_sha256": sha(out / f"samples_{task}.json"),
            "scores_sha256": sha(out / "per_question_scores.jsonl"),
            "traces_sha256": sha(out / "token_trace.jsonl"),
            "official_metric": official,
            "rows": count,
        }
    check(
        len(fingerprints) == len(runtime_fingerprints) == 1 and matched == set(ref),
        "Cross-part weights or 128-question regression failed",
    )
    scores, native_scores, delta = {}, {}, {}
    for task, count in (("textvqa_val", 5000), ("ocrbench", 1000)):
        check(set(values[task]) == set(range(count)), f"{task}: incomplete full corpus")
        ordered = [values[task][i] for i in range(count)]
        scores[task] = 100 * math.fsum(v["score"] for v in ordered) / count
        native_scores[task] = 100 * math.fsum(v["native_score"] for v in ordered) / count
        check(
            math.isclose(
                native_scores[task], read(native / "report.json")["scores"][task], abs_tol=1e-8
            ),
            "Native reference score drift",
        )
        delta[task] = scores[task] - native_scores[task]
        save(STAGE / f"{task}-full-scores.json", ordered)
    report = {
        "scope": SCOPE,
        "scores_percent": scores,
        "counts": {"textvqa_val": 5000, "ocrbench": 1000},
        "checkpoint_sha256": registered["checkpoint_sha256"],
        "complete_partition_fusion_sha256": fingerprints.pop(),
        "forward_runtime_weights_sha256": runtime_fingerprints.pop(),
        "native_scores_percent": native_scores,
        "isolated_4_4_minus_native_8_8_pp": delta,
        "independent_4_4_regression": {
            "questions": 128,
            "all_question_ids_responses_scores_input_hashes_generation_output_ids_exact": True,
        },
        "native_checkpoint_endpoint_previously_verified": 128,
        "failures_in_final_partitions": 0,
        "sources": sources,
    }
    save(STAGE / "full-report.json", report)
    print(json.dumps({"scores_percent": scores, "counts": report["counts"]}), flush=True)


def gate_ready(path):
    if not path.is_file():
        return False
    data = read(path)
    if path.name == "rtn-paired.json":
        return data["n"] == data["images"] == 128 and "modal_minus_contiguous" in data
    if path.name == "spectral-full-paired.json":
        return all(data["tasks"][k]["n"] == n for k, n in (("textvqa", 5000), ("ocrbench", 1000)))
    if path.name == "paired.json":
        return data["questions"] == data["images"] == 128 and set(data["scores"]) == {
            "uniform",
            "fitted",
            "shuffled",
        }
    return bool(data)


def lock(handle):
    import fcntl

    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def nvidia(gpu, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), query, "--format=csv,noheader,nounits"], text=True
    ).strip()


class RunningPart(NamedTuple):
    part: str
    folder: Path
    process: subprocess.Popen
    gpu_lock: TextIO


def start_part(part, gpu, memory, controller, devlock):
    # Reserve the attempt name even when the evaluator fails before creating its output.
    number = max((int(p.suffix[4:]) for p in attempts(part)), default=0) + 1
    out = STAGE / f"{part}.try{number:03d}"
    out.mkdir(exist_ok=False)
    result_dir = out / "results"
    log = out / "evaluation.log"
    cap = memory - 1200
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HOME": str(PROJECT / ".hf"),
        "HF_DATASETS_CACHE": str(SOURCE / "task-snapshots"),
        "TMPDIR": str(STAGE / "tmp"),
        "PYTHONPATH": f"{STAGE}:{SOURCE}/SplitQ/src:{SOURCE}/lmms-9c030a5",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    cmd = [
        sys.executable,
        "-u",
        str(STAGE / "eval_splitq_all4_full.py"),
        "--part",
        part,
        "--cap-mib",
        str(cap),
        "--output",
        str(result_dir),
    ]
    save(
        out / "admission.json",
        {
            "gpu": gpu,
            "free_mib": memory,
            "cap_mib": cap,
            "compute_pids_at_admission": [],
            "time": time.strftime("%F %T"),
            "command": cmd,
        },
    )
    try:
        with log.open("x", encoding="utf8") as output:
            process = subprocess.Popen(
                cmd,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=STAGE,
                pass_fds=(controller.fileno(), devlock.fileno()),
            )
    except OSError as exc:
        save(out / "process.json", {"returncode": None, "stage": "launch failed", "error": str(exc)})
        print(f"{out.name} launch failed: {exc}", flush=True)
        return None
    return RunningPart(part, out, process, devlock)


def collect_finished(active):
    for gpu, job in list(active.items()):
        code = job.process.poll()
        if code is None:
            continue
        result = job.folder / "results"
        finished = code == 0 and (result / "partition.json").is_file()
        save(
            job.folder / "process.json",
            {
                "returncode": code,
                "partition_complete": finished,
                "time": time.strftime("%F %T"),
                "output": str(result),
            },
        )
        job.gpu_lock.close()
        del active[gpu]
        if not finished:
            print(f"{job.folder.name} needs review: {job.folder / 'evaluation.log'}", flush=True)


def admit(gpu, pending, retry, controller):
    devlock = (LOCKS / f"gpu-{gpu}.lock").open("a")
    job = None
    try:
        if not lock(devlock) or nvidia(gpu, "--query-compute-apps=pid"):
            return None
        available = int(nvidia(gpu, "--query-gpu=memory.free"))
        part = next(
            (p for p in pending if available >= (21500 if p in ("textvqa-long", "ocrbench") else 15000)),
            None,
        )
        if part is None:
            return None
        pending.remove(part)
        retry.discard(part)
        job = start_part(part, gpu, available, controller, devlock)
        return job
    finally:
        if job is None:
            devlock.close()


def queue(gates, retry, controller):
    (STAGE / "tmp").mkdir(exist_ok=True)
    while True:
        missing = [str(p) for p in gates if not gate_ready(p)]
        if missing:
            save(
                STAGE / "status.json",
                {"phase": "waiting for priority completion reports", "pending": missing},
            )
            time.sleep(30)
            continue
        break
    active = {}
    try:
        while True:
            collect_finished(active)
            running = {job.part for job in active.values()}
            pending = [
                p
                for p in PARTS
                if p not in running and not completed(p) and (not attempts(p) or p in retry)
            ]
            if not pending and not active:
                break
            for gpu in (3, 2, 1, 0):
                if gpu in active or not pending:
                    continue
                job = admit(gpu, pending, retry, controller)
                if job is not None:
                    active[gpu] = job
            save(
                STAGE / "status.json",
                {
                    "phase": "running" if active else "waiting for clear GPU",
                    "pending": pending,
                    "active": {
                        str(gpu): {"part": job.part, "pid": job.process.pid, "attempt": job.folder.name}
                        for gpu, job in active.items()
                    },
                },
            )
            time.sleep(5 if active else 20)
    except Exception as exc:
        save(
            STAGE / "status.json",
            {
                "phase": "controller error",
                "error": str(exc),
                "children_at_exit": {str(gpu): job.process.pid for gpu, job in active.items()},
            },
        )
        raise
    finally:
        # Inherited controller and GPU fds keep surviving evaluators isolated even if the controller exits.
        for job in active.values():
            job.gpu_lock.close()
    blocked = [part for part in PARTS if not completed(part)]
    if blocked:
        save(
            STAGE / "status.json",
            {
                "phase": "needs failure review",
                "parts": blocked,
                "recovery": "Inspect preserved attempts, then use --retry PART with sufficient memory.",
            },
        )
        raise RuntimeError(f"Unresolved partitions: {blocked}; no aggregate score published")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--register",
        action="store_true",
        help="Freeze code, ids, reference and priority paths without starting workers",
    )
    action.add_argument(
        "--audit", action="store_true", help="Recheck completed local parts; no GPU access"
    )
    parser.add_argument(
        "--after",
        type=Path,
        action="append",
        default=[],
        help="Verified 7B transfer-pilot/paired.json; other explicit completion reports are optional",
    )
    parser.add_argument(
        "--retry",
        choices=PARTS,
        action="append",
        default=[],
        help="New, separate attempt for a reviewed incomplete partition",
    )
    args = parser.parse_args()
    if STAGE.name != "masquant-splitq-all4-full-20261203":
        parser.error("Deploy the scripts in the independent masquant-splitq-all4-full-20261203 stage")
    with (STAGE / "controller.lock").open("a") as controller:
        if not lock(controller):
            raise RuntimeError("A controller or evaluator already holds this queue lock")
        manifest = STAGE / "registered.json"
        gates = [str(p.resolve()) for p in args.after]
        if manifest.is_file() and not gates:
            gates = read(manifest)["required_completion_reports"]
        if not any(Path(p).parts[-2:] == ("transfer-pilot", "paired.json") for p in gates):
            parser.error("Register the 7B transfer-pilot/paired.json path with --after")
        registered = registration(sorted(set(gates)))
        if manifest.exists():
            check(read(manifest) == registered, "Registered source, plan or prerequisite changed")
        else:
            save(manifest, registered)
        if args.register:
            return
        if not args.audit:
            queue([Path(p) for p in gates], set(args.retry), controller)
        audit(registered)
        save(STAGE / "status.json", {"phase": "complete", "report": "full-report.json"})


if __name__ == "__main__":
    main()
