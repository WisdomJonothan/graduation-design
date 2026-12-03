"""Run OCRBench v1 using lmms-eval 0.4.0 and a local FP16 Qwen adapter."""

import argparse
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from time import perf_counter
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from accelerate import Accelerator
from lmms_eval import evaluator
from lmms_eval.api.model import lmms
from lmms_eval.tasks import TaskManager
from PIL import Image, ImageDraw
from transformers import AutoProcessor

from fp16_baseline import DATA, DEFAULT_MODEL, MAX_PIXELS, ROOT, TASK_SOURCE, answer, load_model


class QwenFP16(lmms):
    def __init__(self, path, gpu_mib, fixture=False, journal=None, data=None):
        super().__init__()
        self.accelerator = Accelerator()
        self.device = self.accelerator.device
        self.fixture = fixture
        self.traces = {}
        self.journal = journal
        self.dtype = None
        self.device_map = None
        if not fixture:
            self.model = load_model(path, gpu_mib)
            self.config = self.model.config
            self.dtype = str(self.model.dtype)
            self.device_map = self.model.hf_device_map
            self.processor = AutoProcessor.from_pretrained(
                path, max_pixels=MAX_PIXELS, use_fast=False, local_files_only=True
            )

        if journal is not None:
            self.prepare_journal(path, data)

    def prepare_journal(self, path, data):
        digest = hashlib.sha256()
        for file in (Path(__file__), ROOT / "fp16_baseline.py", TASK_SOURCE,
                     path / "config.json", path / "model.safetensors.index.json", data):
            with file.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        identity = json.dumps({"path": str(path.resolve()), "digest": digest.hexdigest(),
                               "dtype": self.dtype, "device_map": self.device_map}, sort_keys=True)
        with self.journal:
            self.journal.execute("CREATE TABLE IF NOT EXISTS run (identity TEXT NOT NULL)")
            self.journal.execute(
                "CREATE TABLE IF NOT EXISTS answers (doc_id INTEGER PRIMARY KEY, request TEXT, trace TEXT)"
            )
            previous = self.journal.execute("SELECT identity FROM run").fetchone()
            if previous is None:
                self.journal.execute("INSERT INTO run VALUES (?)", (identity,))
            elif previous[0] != identity:
                raise RuntimeError("Saved OCRBench answers use a different model, data, code or device map")

    def loglikelihood(self, requests):
        raise NotImplementedError("OCRBench uses generate_until")

    def generate_until_multi_round(self, requests):
        raise NotImplementedError("OCRBench uses single-turn image and text requests")

    def generate_until(self, requests):
        outputs = []
        for request in requests:
            context, options, to_visual, index, task, split = request.args
            images = to_visual(self.task_dict[task][split][index])
            if len(images) != 1:
                raise RuntimeError(f"Expected one image at OCRBench row {index}, got {len(images)}")
            if self.fixture:
                outputs.append("__evaluation_fixture__")
                continue
            request_key = json.dumps([context, options], sort_keys=True)
            cached = None if self.journal is None else self.journal.execute(
                "SELECT trace FROM answers WHERE doc_id = ? AND request = ?", (index, request_key)
            ).fetchone()
            if cached is None:
                start = perf_counter()
                inference = answer(self.model, self.processor, images[0], context, options["max_new_tokens"])
                inference["elapsed_seconds"] = round(perf_counter() - start, 4)
                if self.journal is not None:
                    with self.journal:
                        self.journal.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)",
                                             (index, request_key, json.dumps(inference, ensure_ascii=False)))
            else:
                inference = json.loads(cached[0])
            self.traces[index] = inference
            if len(self.traces) % 25 == 0:
                print(f"OCRBench processed {len(self.traces)} image questions", flush=True)
            prediction = inference["prediction"]
            stops = options.get("until", [])
            for stop in ([stops] if isinstance(stops, str) else stops):
                if stop:
                    prediction = prediction.split(stop, 1)[0]
            outputs.append(prediction)
        return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--gpu-mib", type=int, default=4800)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true", help="Save and reuse answers for an identical run")
    parser.add_argument("--verify-image", action="store_true", help="Check a known visual answer before evaluation")
    parser.add_argument("--fixture", action="store_true", help="Verify the official evaluator without model inference")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 1000:
        parser.error("--limit must be between 1 and 1000")
    if args.fixture and args.limit is None:
        parser.error("--fixture requires an explicit sample limit")
    if args.fixture and (args.resume or args.verify_image):
        parser.error("--resume and --verify-image require real model inference")
    if not args.data.is_file():
        raise FileNotFoundError(args.data)

    output_name = "evaluator-fixture" if args.fixture else (f"official-subset-{args.limit}" if args.limit else "official-full")
    output = ROOT / "results" / output_name
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with ExitStack() as stack:
        journal = stack.enter_context(closing(sqlite3.connect(output / "predictions.sqlite"))) if args.resume else None
        adapter = QwenFP16(args.model, args.gpu_mib, fixture=args.fixture, journal=journal, data=args.data)
        if args.verify_image:
            image = Image.new("RGB", (224, 224), "white")
            ImageDraw.Draw(image).ellipse((42, 42, 182, 182), fill="#e00000")
            question = "What color is the circle? Answer with one word."
            inference = answer(adapter.model, adapter.processor, image, question, 8)
            expected = "red"
            observed = inference["prediction"].lower().strip().rstrip(".!")
            verification = inference | {"question": question, "expected": expected,
                                        "correct": observed == expected, "dtype": adapter.dtype,
                                        "device_map": adapter.device_map}
            image.save(output / "known-image.png")
            (output / "known-image.json").write_text(
                json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Known-image answer: {inference['prediction']!r}, expected {expected!r}", flush=True)
            if not verification["correct"]:
                raise RuntimeError("Known-image visual check failed")
        task_dir = Path(stack.enter_context(TemporaryDirectory(dir=output)))
        task_yaml = TASK_SOURCE.with_name("ocrbench.yaml").read_text(encoding="utf-8")
        original = "dataset_path: echo840/OCRBench\ndataset_kwargs:\n  token: True"
        if original not in task_yaml:
            raise RuntimeError("Unexpected upstream OCRBench dataset configuration")
        local = "dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    test: " + json.dumps(args.data.resolve().as_posix())
        (task_dir / "ocrbench.yaml").write_text(task_yaml.replace(original, local, 1), encoding="utf-8")
        shutil.copyfile(TASK_SOURCE, task_dir / "utils.py")
        results = evaluator.simple_evaluate(
            model=adapter, tasks=["ocrbench"], num_fewshot=0, batch_size=1,
            limit=args.limit, gen_kwargs="max_new_tokens=128", log_samples=True,
            task_manager=TaskManager(include_path=str(task_dir), include_defaults=False),
            cli_args=SimpleNamespace(output_path=str(output), process_with_media=False),
        )
    samples = results.pop("samples")
    if not args.fixture:
        for sample in samples["ocrbench"]:
            sample["inference"] = adapter.traces[sample["doc_id"]]
    results["execution"] = {
        "fixture": args.fixture, "sample_count": len(samples["ocrbench"]),
        "dtype": adapter.dtype, "device_map": adapter.device_map,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "dataset_revision": "92a54bd1384387c178d5a07140a2d85e0a3d12e1",
    }
    for name, payload in (("summary.json", results), ("samples.json", samples)):
        (output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                                   encoding="utf-8")
    print(results["results"])


if __name__ == "__main__":
    main()

