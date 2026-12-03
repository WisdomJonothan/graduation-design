"""Use the frozen text-only channel order for every modality in the full comparison."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import types

from group_worker import claim, idle, plans, prior, project, python, read, root


def evaluate(plan, output):
    sys.path[:0] = [str(project), str(project / "author/masquant")]
    ids = read(prior / plan)["original_doc_ids"]
    argv = ["group_ablation_eval.py", "--kind", "text-shared", "--output", str(output)]
    if plan == "ocrbench-plan.json":
        assert ids == list(range(1000))
        import ocr_full_candidate
        interface = types.ModuleType("clip_holdout_eval")
        interface.evaluate_model = lambda path, model, directory, limit: ocr_full_candidate.evaluate_model(path, model, directory)
        sys.modules["clip_holdout_eval"] = interface
    else:
        argv += ["--plan", str(prior / plan)]
    sys.argv = argv
    runpy.run_path(str(project / argv[0]), run_name="__main__")


def worker(gpu, after):
    check = read(root / "text-shared128-paired.json")
    assert check["n"] == 128
    while Path(f"/proc/{after}").exists():
        time.sleep(25)
    for plan in plans:
        label = "text-order-" + plan.split("-plan")[0]
        with (root / f"{label}.lock").open("a") as job:
            if not claim(job) or (root / (label + ".done")).exists():
                continue
            with (root / f"gpu-{gpu}.lock").open("a") as card:
                fcntl.flock(card.fileno(), fcntl.LOCK_EX)
                while not idle(gpu):
                    time.sleep(25)
                for attempt in [1, 2]:
                    output = root / f"{label}.try{attempt}"
                    log = root / f"{label}.try{attempt}.log"
                    if not log.exists() and not output.exists():
                        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
                               "HF_HOME": str(project/".hf"), "HF_DATASETS_CACHE": str(root/"datasets-cache"),
                               "PYTHONUNBUFFERED":"1", "PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}
                        with log.open("x") as handle:
                            subprocess.run([python, __file__, "--plan", plan, "--output", output], cwd=project,
                                           env=env, stdout=handle, stderr=subprocess.STDOUT)
                    if (output / "summary.json").is_file():
                        spec = read(output / "ablation.json")
                        assert spec["kind"] == "text-shared" and spec["same_mapping_all_modalities"]
                        data = read(output / "samples.json")
                        sample_count = len(next(iter(data.values())))
                        assert sample_count == len(read(prior / plan)["original_doc_ids"])
                        if plan != "ocrbench-plan.json":
                            assert read(output / "holdout_manifest.json")["original_doc_ids"] == read(prior / plan)["original_doc_ids"]
                        (root / (label + ".done")).write_text(json.dumps({"target": str(output), "plan": plan}))
                        break
                else:
                    (root / (label + ".failed")).write_text("See attempt logs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int)
    p.add_argument("--after", type=int)
    p.add_argument("--plan")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.plan:
        evaluate(args.plan, args.output)
    else:
        worker(args.gpu, args.after)
