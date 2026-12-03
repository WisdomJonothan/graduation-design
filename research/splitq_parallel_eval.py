"""Run the original SplitQ evaluator on disjoint official validation rows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
PROJECT = Path.home() / "masquant-repro"
CACHE = ROOT / "task-snapshots"
LOCKS = ROOT.parent / "masquant-full-groups-20261201"
OUTPUT = ROOT / "author-eval-parallel"
LONG_TEXTVQA = {787, 1681, 2145, 2157, 2158}
PARTS = {"ocrbench": None, "textvqa-long": sorted(LONG_TEXTVQA)}
PARTS.update({f"textvqa-{i}": [q for q in range(i * 1250, (i + 1) * 1250) if q not in LONG_TEXTVQA]
              for i in range(4)})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, result):
    pending = path.with_suffix(".writing")
    pending.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def install_partition(ids):
    from splitq.evaluation import cache
    original_install = cache.install_cache_loader

    def install_selection(root):
        import datasets

        original = original_install(root)
        loader = datasets.load_dataset

        def select(path, name=None, *args, **kwargs):
            data = loader(path, name, *args, **kwargs)
            if path == "lmms-lab/textvqa" and ids is not None:
                assert not kwargs.get("split") and len(data["validation"]) == 5000
                return datasets.DatasetDict({"validation": data["validation"].select(ids)})
            return data

        datasets.load_dataset = select
        return original

    cache.install_cache_loader = install_selection


def record_predictions(output):
    import torch
    from splitq.evaluation import qwen

    original = qwen.SplitQQwenEval.generate_until
    original_progress = qwen.tqdm

    def quiet_progress(*args, **kwargs):
        kwargs["disable"] = True
        return original_progress(*args, **kwargs)

    def logged(self, requests):
        results = []
        with (
            (output / "predictions.jsonl").open("x", encoding="utf-8") as responses,
            (output / "failures.jsonl").open("x", encoding="utf-8") as failures,
        ):
            for i, request in enumerate(requests, 1):
                doc_id = int(request.args[3])
                failure = None
                try:
                    result, = original(self, [request])
                except torch.OutOfMemoryError as error:
                    failure = {"doc_id": doc_id, "error": type(error).__name__, "message": str(error)}
                    failures.write(json.dumps(failure) + "\n")
                    failures.flush()
                    torch.cuda.empty_cache()
                    result = ""
                responses.write(json.dumps({"doc_id": doc_id, "prediction": result, "failure": failure},
                                           ensure_ascii=False) + "\n")
                responses.flush()
                results.append(result)
                if i % 25 == 0:
                    print(f"SplitQ evaluated {i}/{len(requests)}", flush=True)
        return results

    qwen.tqdm = quiet_progress
    qwen.SplitQQwenEval.generate_until = logged


def eval_part(name, cap_mib):
    from splitq import evaluate
    import torch

    device = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1, cap_mib * 2**20 / device.total_memory))
    ids = PARTS[name]
    install_partition(ids)
    task = "ocrbench" if ids is None else "textvqa_val"
    dest = OUTPUT / name
    record_predictions(dest)
    sys.argv = [
        "splitq.evaluate", "--checkpoint", str(ROOT / "author-default-w4a4"), "--model-path",
        str(PROJECT / "models/Qwen2.5-VL-3B-Instruct"), "--tasks", task,
        "--cache-root", str(CACHE), "--output-dir", str(dest),
    ]
    evaluate.main()
    count = 1000 if ids is None else len(ids)
    samples = read(dest / f"samples_{task}.json")
    assert len(samples) == count and sorted(r["doc_id"] for r in samples) == list(range(count))
    if (dest / "failures.jsonl").stat().st_size:
        raise RuntimeError(f"Preserved completed rows for selective repair in {dest}")
    write(dest / "partition.json", {"task": task, "original_doc_ids": ids, "count": count})


def free_mib(gpu):
    return int(subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
                                       "--format=csv,noheader,nounits"], text=True).strip())


def worker(gpu):
    import fcntl

    def acquire(handle):
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    while True:
        pending = [name for name in PARTS if not (OUTPUT / name / "partition.json").exists()
                   and not (OUTPUT / f"{name}.failed.json").exists()]
        if not pending:
            return
        processed = False
        with (LOCKS / f"gpu-{gpu}.lock").open("a") as gpu_lock:
            if acquire(gpu_lock):
                available = free_mib(gpu)
                for name in pending:
                    floor = 21500 if name in ("ocrbench", "textvqa-long") else 13500
                    if available < floor:
                        continue
                    with (OUTPUT / f"{name}.lock").open("a") as task:
                        if not acquire(task) or (OUTPUT / name).exists():
                            continue
                        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
                               "HF_DATASETS_OFFLINE": "1", "HF_HOME": str(PROJECT / ".hf"),
                               "HF_DATASETS_CACHE": str(CACHE), "TMPDIR": str(ROOT / "tmp"),
                               "OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6",
                               "PYTHONPATH": f"{ROOT}/SplitQ/src:{ROOT}/lmms-9c030a5",
                               "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
                        cap = min(20500, available - 1450)
                        print(time.strftime("%F %T"), name, "GPU", gpu, "cap", cap, flush=True)
                        with (OUTPUT / f"{name}.log").open("x") as log:
                            result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--part", name,
                                                     "--cap-mib", str(cap)], env=env, stdout=log, stderr=subprocess.STDOUT)
                        if result.returncode != 0:
                            write(OUTPUT / f"{name}.failed.json", {"returncode": result.returncode})
                        processed = True
                        break
        if not processed:
            time.sleep(16)


def audit():
    import pyarrow.parquet as pq

    expected_questions = [row["question_id"] for path in sorted((PROJECT / "data/textvqa-val").glob("validation-*.parquet"))
                          for row in pq.read_table(path, columns=["question_id"]).to_pylist()]
    assert len(expected_questions) == 5000
    official = {}
    merged = {}
    digest = read(ROOT / "author-default-w4a4/manifest.json")["checkpoint"]["sha256"]
    for name, ids in PARTS.items():
        folder = OUTPUT / name
        spec = read(folder / "partition.json")
        assert spec["original_doc_ids"] == ids
        assert read(folder / "run.json")["checkpoint_sha256"] == digest
        task = spec["task"]
        samples = sorted(read(folder / f"samples_{task}.json"), key=lambda row: row["doc_id"])
        if ids is None:
            assert len(samples) == 1000
            official[task] = 100 * read(folder / "metrics.json")["results"][task]["ocrbench_accuracy,none"]
        else:
            assert len(samples) == len(ids)
            for idx, row in zip(ids, samples):
                assert row["doc"]["question_id"] == expected_questions[idx] and idx not in merged
                row["doc_id"] = idx
                row["arguments"][2] = idx
                merged[idx] = row
    assert set(merged) == set(range(5000))
    official["textvqa_val"] = sum(row["exact_match"] for row in merged.values()) / 50
    write(OUTPUT / "samples_textvqa_val.json", [merged[i] for i in range(5000)])
    report = {"scope": "Native SplitQ settings and scorer with disjoint TextVQA validation partitions",
              "scores": official, "counts": {"ocrbench": 1000, "textvqa_val": 5000}, "checkpoint_sha256": digest}
    write(OUTPUT / "report.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=PARTS)
    parser.add_argument("--cap-mib", type=int)
    args = parser.parse_args()
    if args.part:
        eval_part(args.part, args.cap_mib)
        return
    OUTPUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in [pool.submit(worker, gpu) for gpu in (0, 1, 2, 3)]:
            result.result()
    if any(OUTPUT.glob("*.failed.json")):
        raise RuntimeError("Inspect failed native partitions before aggregating")
    audit()


if __name__ == "__main__":
    main()
