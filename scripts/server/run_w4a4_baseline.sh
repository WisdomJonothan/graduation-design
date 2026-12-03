#!/usr/bin/env bash
set -euo pipefail
root="${MASQUANT_ROOT:-$HOME/masquant-repro}"
python="$root/.venv-fa312/bin/python"
model="$root/models/Qwen2.5-VL-3B-Instruct"
work="$root/results/w4a8-work"
a4="$root/results/w4a4-work"
# Public-code W4A4 extension; not an exact paper W4A4 accuracy recipe.
# Audit server loss implementation and GPU availability before launching.
for file in "$python" "$root/run_quant_control.py" "$root/author_eval.py" "$root/eval_textvqa_w4a4.py" "$work/Qwen2.5-VL-3B-Instruct-text-vision-128.pt"; do
    test -s "$file" || { echo "Missing: $file"; exit 1; }
done
test ! -e "$a4" || { echo "Existing W4A4 directory: refusing reuse"; exit 1; }
mkdir "$a4"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 HF_HOME="$root/.hf"
export inference_mode=split_scales PYTHONPATH="$root:${PYTHONPATH:-}"
cd "$root/author/masquant"
sha256sum main.py infer_mas.py quantize/masquant.py quantize/int_linear.py quantize/svd_utils.py > "$a4/source.sha256"
sha256sum ./cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache > "$a4/calibration.sha256"
"$python" - <<'PY' > "$a4/environment.txt"
import importlib.metadata as metadata
import sys

print(sys.version)
for entry in sorted(metadata.distributions(), key=lambda item: item.metadata["Name"].lower()):
    print(f'{entry.metadata["Name"]}=={entry.version}')
PY
echo "Training W4A4 MAS scales"
"$python" main.py --model "$model" --mode train --epochs 2 --wbits 4 --abits 4 --let --loss_multi_modal_mae_alpha \
    --dataset-type text-vision --nsamples 128 --seed 2 --batch_size 1 --let_lr 0.05 --symmetric --group_size 0 \
    --act-scales "$work/Qwen2.5-VL-3B-Instruct-text-vision-128.pt" --output_dir "$a4/training" > "$root/w4a4-train.log" 2>&1
scales=$(find "$a4/training" -name mas_parameters.pth -type f -print -quit)
test -s "$scales"
"$python" - "$scales" <<'PY'
import sys
import torch

scales = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
if set(scales) != set(range(36)) or not all(scales.values()):
    raise RuntimeError("Expected learned parameters for all 36 layers")
for layer, params in scales.items():
    for name, value in params.items():
        if not torch.isfinite(value).all():
            raise RuntimeError(f"Nonfinite MAS parameter in layer {layer}: {name}")
print("Verified finite MAS parameters in all 36 layers")
PY
common=(--model "$model" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 4
 --quantize --LR --rank 0.2 --quant_cmc 0 --n_cali_samples 128 --cali_data_type vision-audio-only
 --seed 2 --scales_path "$scales" --save_white_matrix_path "$a4/white-matrix.pt"
 --save_low_rank_adapters "$a4/cmc-rank02.pt" --output_dir "$a4/inference")
echo "Building W4A4 CMC and running five TextVQA pilot questions"
"$python" "$root/eval_textvqa_w4a4.py" --variant w4a4 --limit 5 "${common[@]}" > "$a4/pilot.log" 2>&1
test -s "$a4/cmc-rank02.pt"
test -s "$root/results/author-textvqa-w4a4-5/summary.json"
test ! -s "$root/results/author-textvqa-w4a4-5/failures.jsonl" || { echo "TextVQA pilot encountered inference failures"; exit 1; }
echo "Evaluating full OCRBench"
EXPERIMENT_LABEL=w4a4-cmc "$python" "$root/run_quant_control.py" --model "$model" --net qwen2.5-vl-3b --mode infer \
    --wbits 4 --abits 4 --quantize --LR --rank 0.2 --quant_cmc 0 --n_cali_samples 128 \
    --cali_data_type vision-audio-only --seed 2 --limit_multimodal 1.0 --scales_path "$scales" \
    --save_white_matrix_path "$a4/white-matrix.pt" --save_low_rank_adapters "$a4/cmc-rank02.pt" \
    --output_dir "$a4/inference" > "$root/w4a4-cmc.log" 2>&1
test -s "$root/results/author-w4a4-cmc-full/summary.json"
echo "Evaluating full TextVQA validation"
"$python" "$root/eval_textvqa_w4a4.py" --variant w4a4 "${common[@]}" > "$a4/textvqa.log" 2>&1
test -s "$root/results/author-textvqa-w4a4-full/summary.json"
echo "W4A4 completed"
