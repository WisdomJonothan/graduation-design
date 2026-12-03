from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "Qwen2.5-VL-3B-Instruct"
TASK_SOURCE = ROOT / "评测源码" / "lmms_eval" / "tasks" / "ocrbench" / "utils.py"
DATA = ROOT / "data" / "ocrbench-test.parquet"


def ocrbench_functions():
    # The official utility imports an output-file helper only used by its
    # aggregation function. Read the published per-example functions verbatim.
    import ast

    source = ast.parse(TASK_SOURCE.read_text(encoding="utf-8"))
    names = {"ocrbench_doc_to_text", "ocrbench_doc_to_visual", "ocrbench_process_results"}
    functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names:
        raise RuntimeError("Unexpected lmms-eval OCRBench task source")
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(TASK_SOURCE), "exec"), namespace)
    return namespace


def make_inputs(processor, image, question):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG")
    jpeg = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [
        {"type": "image", "image": jpeg},
        {"type": "text", "text": question},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(messages)
    return prompt, processor(text=[prompt], images=images, return_tensors="pt")


def load_model(path, gpu_mib):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch environment is required")
    index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    missing = [shard for shard in sorted(set(index["weight_map"].values())) if not (path / shard).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing full checkpoint shard(s): {', '.join(missing)}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.float16, attn_implementation="flash_attention_2",
        device_map={"": 0}, local_files_only=True,
    ).eval()
    if model.dtype != torch.float16 or model.config._attn_implementation != "flash_attention_2":
        raise RuntimeError("Unexpected dtype or attention backend")
    return model


@torch.inference_mode()
def answer(model, processor, image, question, max_new_tokens):
    prompt, inputs = make_inputs(processor, image, question)
    input_tokens = inputs.input_ids.shape[1]
    grid = inputs.image_grid_thw.tolist()
    visual_tokens = int((inputs.input_ids == model.config.image_token_id).sum().item())
    merge_area = processor.image_processor.merge_size ** 2
    expected_visual_tokens = int(inputs.image_grid_thw.prod(dim=1).sum().item()) // merge_area
    if not visual_tokens or visual_tokens != expected_visual_tokens:
        raise RuntimeError(f"Image placeholders {visual_tokens} disagree with processed image grid {grid}")
    inputs = inputs.to("cuda:0")
    generation = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id, use_cache=True,
    )
    if not torch.equal(generation[:, :input_tokens], inputs.input_ids):
        raise RuntimeError("Generated sequence does not begin with the tokenized input")
    generated_ids = generation[:, input_tokens:]
    prediction = processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return {"prompt": prompt, "source_image_size": list(image.size), "image_grid_thw": grid,
            "visual_tokens": visual_tokens, "input_tokens": input_tokens,
            "generated_tokens": generated_ids.shape[1], "prediction": prediction}


def benchmark_rows(path, limit):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != 1000:
        raise ValueError(f"Expected 1000 OCRBench v1 samples, found {parquet.metadata.num_rows}")
    remaining = limit or parquet.metadata.num_rows
    for batch in parquet.iter_batches(batch_size=16):
        for row in batch.to_pylist()[:remaining]:
            yield row
            remaining -= 1
        if remaining == 0:
            break


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "smoke", "ocrbench"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path, default=ROOT / "candy.JPG")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--limit", type=int, default=0, help="OCRBench only. 0 runs all 1000 samples.")
    parser.add_argument("--gpu-mib", type=int, default=4800)
    args = parser.parse_args()
    if not 0 <= args.limit <= 1000:
        parser.error("--limit must be between 0 and 1000")

    processor = AutoProcessor.from_pretrained(
        args.model, local_files_only=True
    )
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    question = "What animal is on the candy?"
    if args.mode == "preflight":
        with Image.open(args.image) as image:
            prompt, inputs = make_inputs(processor, image.convert("RGB"), question)
        assert processor.tokenizer.convert_tokens_to_ids("<|image_pad|>") in inputs.input_ids[0].tolist()
        ocr = ocrbench_functions()
        example = {"answer": ["cat"], "dataset": "test", "question_type": "Scene Text-centric VQA"}
        score = ocr["ocrbench_process_results"]
        assert score(example, ["  Cat\n"])["ocrbench_accuracy"]["score"] == 1
        assert score(example, ["dog"])["ocrbench_accuracy"]["score"] == 0
        summary = {"mode": "processor_and_scorer_only", "prompt": prompt,
                   "image_grid_thw": inputs.image_grid_thw.tolist(),
                   "input_tokens": inputs.input_ids.shape[-1], "scorer_fixture": "passed"}
        if args.data.exists():
            row = next(benchmark_rows(args.data, 1))
            row["image"] = Image.open(io.BytesIO(row["image"]["bytes"]))
            sample_image = ocr["ocrbench_doc_to_visual"](row)[0]
            sample_question = ocr["ocrbench_doc_to_text"](row, {})
            _, sample_inputs = make_inputs(processor, sample_image, sample_question)
            assert score(row, [row["answer"][0]])["ocrbench_accuracy"]["score"] == 1
            summary["ocrbench_first_sample"] = {"question": sample_question,
                "image_grid_thw": sample_inputs.image_grid_thw.tolist(), "scorer_fixture": "passed"}
        save(results / "preflight.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
        return

    model = load_model(args.model, args.gpu_mib)
    metadata = {"dtype": str(model.dtype), "device_map": model.hf_device_map,
                "attention": "flash_attention_2", "model": str(args.model)}
    if args.mode == "smoke":
        with Image.open(args.image) as image:
            result = answer(model, processor, image.convert("RGB"), question, 32)
        save(results / "fp16-smoke.json", metadata | result | {"question": question})
        print(result["prediction"])
        return

    ocr = ocrbench_functions()
    suffix = f"subset-{args.limit}" if args.limit else "full"
    samples = results / f"fp16-ocrbench-{suffix}.jsonl"
    hits = 0
    count = 0
    with samples.open("w", encoding="utf-8") as handle:
        for count, row in enumerate(benchmark_rows(args.data, args.limit), start=1):
            row["image"] = Image.open(io.BytesIO(row["image"]["bytes"]))
            image = ocr["ocrbench_doc_to_visual"](row)[0]
            question = ocr["ocrbench_doc_to_text"](row, {})
            result = answer(model, processor, image, question, 128)
            metric = ocr["ocrbench_process_results"](row, [result["prediction"]])["ocrbench_accuracy"]
            hits += metric["score"]
            handle.write(json.dumps(result | {"row": count - 1, "question": question,
                                               "dataset": row["dataset"], "metric": metric},
                                    ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{count}: {metric['score']}", flush=True)
    expected = args.limit or 1000
    if count != expected:
        raise RuntimeError(f"Expected {expected} answers, got {count}")
    save(results / f"fp16-ocrbench-{suffix}.json",
         metadata | {"sample_count": count, "correct": hits, "accuracy": hits / count,
                     "split": "test", "subset": bool(args.limit)})


if __name__ == "__main__":
    run()

