#!/bin/bash
set -euo pipefail
w=/homeB/wujiaheng/masquant-w4a8-eq-20261201
r="$HOME/masquant-repro"
a="$r/author/masquant"
p="$r/.venv-fa312/bin/python"
export PYTHONUNBUFFERED=1 HF_HOME="$r/.hf" inference_mode=split_scales CUDA_VISIBLE_DEVICES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$a:$r"
cd "$a"
diff -u quantize/masquant.py "$w/source/quantize/masquant.py" > "$w/loss.patch" || test $? = 1
sha256sum main.py "$w/source/main.py" quantize/masquant.py "$w/source/quantize/masquant.py" cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache > "$w/inputs.sha256"
echo "START calibration $(date -Iseconds)"
"$p" "$w/source/main.py" --model "$r/models/Qwen2.5-VL-3B-Instruct" --mode train --epochs 2 --wbits 4 --abits 8 --let --loss_multi_modal_mae_alpha --dataset-type text-vision --nsamples 128 --seed 2 --symmetric --group_size 0 --act-scales "$r/results/w4a8-work/Qwen2.5-VL-3B-Instruct-text-vision-128.pt" --output_dir "$w/training" > "$w/train.log" 2>&1
s=$(find "$w/training" -name mas_parameters.pth -print -quit)
"$p" - "$s" <<'PY'
import torch,sys
s=torch.load(sys.argv[1],map_location="cpu",weights_only=True)
assert set(s)==set(range(36)) and all(p and all(torch.isfinite(v).all() for v in p.values()) for p in s.values())
PY
args=(--model "$r/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 8 --quantize --LR --rank 0.2 --quant_cmc 0 --n_cali_samples 128 --cali_data_type vision-audio-only --seed 2 --limit_multimodal 1.0 --scales_path "$s" --save_white_matrix_path "$w/white.pt" --save_low_rank_adapters "$w/cmc.pt" --output_dir "$w/inference")
echo "START CMC and OCRBench $(date -Iseconds)"
EXPERIMENT_LABEL=w4a8-eq1-20261201 "$p" "$r/run_quant_control.py" "${args[@]}" > "$w/ocr.log" 2>&1
echo "START TextVQA $(date -Iseconds)"
"$p" "$w/eval_textvqa.py" --variant w4a8 "${args[@]}" > "$w/textvqa.log" 2>&1
echo "DONE $(date -Iseconds)"
