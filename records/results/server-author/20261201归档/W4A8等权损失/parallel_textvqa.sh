#!/bin/bash
set -euo pipefail
w=/homeB/wujiaheng/masquant-w4a8-eq-20261201
r="$HOME/masquant-repro"
a="$r/author/masquant"
p="$r/.venv-fa312/bin/python"
export PYTHONUNBUFFERED=1 HF_HOME="$r/.hf" inference_mode=split_scales CUDA_VISIBLE_DEVICES="${1:?GPU index}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$a:$r"
cd "$a"
test -s "$w/cmc.pt"
s=$(find "$w/training" -name mas_parameters.pth -print -quit)
args=(--model "$r/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 8 --quantize --LR --rank 0.2 --quant_cmc 0 --n_cali_samples 128 --cali_data_type vision-audio-only --seed 2 --limit_multimodal 1.0 --scales_path "$s" --save_white_matrix_path "$w/white.pt" --save_low_rank_adapters "$w/cmc.pt" --output_dir "$w/inference")
"$p" "$w/eval_textvqa.py" --variant w4a8 "${args[@]}"
