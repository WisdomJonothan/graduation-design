"""Evaluate the same frozen TextVQA images on 7B with the author VL adapter."""
import argparse
import inspect
import json
import os
from pathlib import Path
import runpy
import sys

import torch


root = Path.home() / "masquant-repro"
work = Path("/homeB/wujiaheng/masquant-cal7b-20261201")
model_path = work / "Qwen2.5-VL-7B-Instruct"
plan = Path("/homeB/wujiaheng/masquant-replication128-20261201/plan.json")
author = root / "author/masquant"
stream = Path("/homeB/wujiaheng/masquant-stream-infer-20261201")
sys.path[:0] = [str(author), str(root), str(stream)]


def score(model, target):
    from textvqa_by_manifest import evaluate_model
    assert len(model.model.language_model.layers) == 28
    target.mkdir(exist_ok=False)
    (target / "evaluation-plan.json").write_bytes(plan.read_bytes())
    evaluate_model(str(model_path), model.eval(), target, 128)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bf16", "native"])
    args = parser.parse_args()
    assert json.loads((model_path / "READY.json").read_text())["remote_verified"]
    evidence = json.loads((stream / "gpu-3b-check/comparison.json").read_text()) if args.mode == "native" else None
    target = work / (args.mode + "-textvqa128")
    os.environ.update(STUDY_QUESTION_PLAN=str(plan), DECODE_CACHE="1", EOS_BIAS="0", inference_mode="split_scales")
    assert len(json.loads(plan.read_text())["question_ids"]) == 128
    if args.mode == "bf16":
        from models.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path), torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="flash_attention_2")
        score(model, target)
        return
    assert evidence["passed"] and evidence["all_projection_hashes_exact"]
    import main as author_main
    import stream_mas
    from quantize import infer_quant, svd_utils
    # Keep completed factors on the host, using the original CUDA SVD and rank calculation.
    function = svd_utils.modality_err_low_rank_decomposition
    original = inspect.getsource(function)
    assignment = 'low_rank_adapters[name] = adapters'
    assert original.count(assignment) == 1
    on_host = 'low_rank_adapters[name] = {"L": l.cpu(), "R": r.cpu(), "rank": rank_svd}'
    locals_ = {}
    exec(compile(original.replace(assignment, on_host), "<offload-7b-cmc>", "exec"), vars(svd_utils), locals_)
    svd_utils.modality_err_low_rank_decomposition = locals_[function.__name__]
    infer_quant.mas_quantize_model = stream_mas.mas_quantize_model
    author_main.evaluate = lambda llm, config, logger: score(llm.model, target)
    trained, = (work / "training").rglob("mas_parameters.pth")
    parameters = torch.load(trained, map_location="cpu", weights_only=True)
    assert set(parameters) == set(range(28)) and all(
        torch.isfinite(t).all() for layer in parameters.values() for t in layer.values())
    sys.argv = ["infer_mas.py", "--model", str(model_path), "--net", "qwen2.5-vl-7b",
                "--mode", "infer", "--wbits", "4", "--abits", "4", "--quantize", "--LR",
                "--rank", "0.2", "--quant_cmc", "0", "--n_cali_samples", "128",
                "--cali_data_type", "vision-audio-only", "--seed", "2", "--scales_path", str(trained),
                "--cache_dir", str(author / "cache"), "--save_white_matrix_path", str(work / "white.pt"),
                "--save_low_rank_adapters", str(work / "cmc.pt"), "--output_dir", str(work / "loader")]
    os.chdir(author)
    runpy.run_path(str(author / "infer_mas.py"), run_name="__main__")


if __name__ == "__main__":
    main()
