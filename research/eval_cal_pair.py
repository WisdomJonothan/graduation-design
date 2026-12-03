"""Test whether the first four blocks explain the A4 checkpoint regression."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

from fit_widths import checkpoint_scales, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "masquant-repro")
    parser.add_argument("--base", type=int, choices=(4, 8), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    root, out, plan = args.root.resolve(), args.output.resolve(), args.plan.resolve()
    stream = Path("/homeB/wujiaheng/masquant-stream-infer-20261201")
    author_dir = root / "author/masquant"
    sys.path[:0] = [str(root), str(author_dir), str(stream)]
    os.environ.update(inference_mode="split_scales", DECODE_CACHE="1", EOS_BIAS="0",
                      HF_HUB_OFFLINE="1", STUDY_QUESTION_PLAN=str(plan))
    torch.set_num_threads(4)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 11500 * 2**20 / total))
    begin, remainder = 12 - args.base, args.base
    path_head, head = checkpoint_scales(root, begin)
    path_tail, tail = checkpoint_scales(root, remainder)
    assert list(head) == list(tail) == list(range(36))
    mixed = {layer: head[layer] if layer < 4 else tail[layer] for layer in tail}

    def factors(bits):
        path = root / f"results/w4a{bits}-work/cmc-rank02.pt"
        return path, torch.load(path, map_location="cpu", mmap=True, weights_only=True)["vision"]

    cmc_h, bank_h = factors(begin)
    cmc_t, bank_t = factors(remainder)
    assert set(bank_h) == set(bank_t) and len(bank_t) == 216
    adapter = {"vision": {name: (bank_h if int(name.split(".layers.")[1].split(".")[0]) < 4 else bank_t)[name]
                          for name in bank_t}}
    model_path = root / "models/Qwen2.5-VL-3B-Instruct"
    ids = json.loads(plan.read_text())["original_doc_ids"]
    assert len(ids) == len(set(ids)) == 32
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluation-plan.json").write_bytes(plan.read_bytes())
    info = {"base_A": remainder, "head_A": begin, "head_layers": [0, 1, 2, 3],
            "projection_coverage": 252, "width": 64, "weights": 4, "activations": 4,
            "cmc": {"head": str(cmc_h), "tail": str(cmc_t), "layers_from_head": 4,
                    "rank_ratio": .2, "head_modules": 24},
            "scales_sha256": {"head": sha256(path_head), "tail": sha256(path_tail)},
            "scope": "Paired checkpoint replacement in the first four blocks, for diagnosis."}
    write_json(out / "checkpoint-mix.json", info)

    import main as author

    def evaluate(llm, config, logger):
        from group_a4 import install
        from textvqa_by_manifest import evaluate_model

        model = llm.model.cuda().eval()
        mods = install(model, "group64")
        assert len(mods) == 252 and sum(m.Lv is not None for _, m in mods) == 216
        started = time.perf_counter()
        evaluate_model(model_path, model, out, len(ids))
        info["seconds"] = time.perf_counter() - started
        info["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        info["failures"] = len((out / "failures.jsonl").read_text().splitlines())
        if info["failures"]:
            raise RuntimeError(f"Failed questions: {info['failures']}")
        write_json(out / "done.json", info)

    author.evaluate = evaluate
    source = author_dir / "infer_mas.py"
    code = source.read_text()
    changes = {"from quantize.infer_quant import mas_quantize_model": "from stream_mas import mas_quantize_model",
               "scales = torch.load(scales_path)": "scales = mixed_scales",
               "torch.load(save_low_rank_adapters)": "mixed_cmc"}
    for old, new in changes.items():
        assert code.count(old) == 1
        code = code.replace(old, new)
    sys.argv = [str(source), "--model", str(model_path), "--net", "qwen2.5-vl-3b", "--mode", "infer",
                "--wbits", "4", "--abits", "4", "--quantize", "--LR", "--rank", ".2",
                "--quant_cmc", "0", "--scales_path", str(path_tail), "--save_low_rank_adapters", str(cmc_t),
                "--output_dir", str(out / "loader")]
    os.chdir(author_dir)
    exec(compile(code, str(source), "exec"),
         {"__name__": "__main__", "__file__": str(source), "mixed_scales": mixed, "mixed_cmc": adapter})


if __name__ == "__main__":
    main()
