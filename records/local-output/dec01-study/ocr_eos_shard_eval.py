import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from lmms_eval import evaluator
from lmms_eval.tasks import TaskManager

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "author" / "masquant"))


def evaluate_model(model_path, model=None, limit=None, label="fp16"):
    from models.LMMClass import LMMClass
    wrapper = LMMClass(str(model_path), model)
    dtype = str(wrapper.model.dtype)
    attention = wrapper.model.config._attn_implementation
    print(f"dtype={dtype}, attention={attention}", flush=True)
    if model is None and (dtype != "torch.float16" or attention != "flash_attention_2"):
        raise RuntimeError("Unexpected baseline configuration")
    output = ROOT / "results" / f"author-{label}-{limit or 'full'}"
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "评测源码/lmms_eval/tasks/ocrbench"
    with TemporaryDirectory(dir=output) as directory:
        tasks = Path(directory)
        yaml = (source / "ocrbench.yaml").read_text()
        old = "dataset_path: echo840/OCRBench\ndataset_kwargs:\n  token: True"
        assert old in yaml
        local = "dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    test: "
        import os
        import pyarrow.parquet as pq
        part=int(os.environ['DATA_PART'])
        assert part in (0,1) and limit==500
        full=pq.read_table(ROOT/'data/ocrbench-test.parquet')
        assert full.num_rows==1000
        selected=full.slice(part*500,500)
        shard=tasks/'ocr_partition.parquet'
        pq.write_table(selected,shard)
        (output/'partition_manifest.json').write_text(json.dumps({
            'original_doc_ids':list(range(part*500,(part+1)*500)),
            'part':part,'scope':'OCRBench full1000 split into two500 partitions'},indent=2))
        local += json.dumps(str(shard))
        (tasks / "ocrbench.yaml").write_text(yaml.replace(old, local, 1))
        shutil.copyfile(source / "utils.py", tasks / "utils.py")
        result = evaluator.simple_evaluate(
            model=wrapper, tasks=["ocrbench"], num_fewshot=0, batch_size=1,
            limit=limit, gen_kwargs="max_new_tokens=128", log_samples=True,
            task_manager=TaskManager(include_path=str(tasks), include_defaults=False),
            cli_args=SimpleNamespace(output_path=str(output), process_with_media=False),
        )
    samples = result.pop("samples")
    assert len(samples["ocrbench"]) == (limit or 1000)
    result["execution"] = {"dtype": dtype, "attention": attention, "model": str(model_path)}
    for name, value in (("summary", result), ("samples", samples)):
        (output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    print(result["results"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    evaluate_model(ROOT / "models/Qwen2.5-VL-3B-Instruct", limit=args.limit)
