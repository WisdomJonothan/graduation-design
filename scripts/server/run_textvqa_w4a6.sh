#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
python="$root/.venv-fa312/bin/python"
model="$root/models/Qwen2.5-VL-3B-Instruct"
work="$root/results/w4a8-work"
a6="$root/results/w4a6-work"
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 HF_HOME="$root/.hf"
export inference_mode=split_scales
export PYTHONPATH="$root:${PYTHONPATH:-}"

echo "Waiting for OCRBench MAS and SmoothQuant"
while ps -p 1670248 -o stat= | grep -q '^[^Z]'; do sleep 30; done
for label in mas-w4a8 smoothquant-w4a8; do
    test -s "results/author-${label}-full/summary.json" || { echo "Missing OCRBench result for $label"; exit 1; }
done

echo "Verifying TextVQA validation dataset"
(
    cd "$root/data/textvqa-val"
    sha256sum -c <<'CHECKSUM'
491649b5b8add2c5bde13a1e36707002fcd11898699255d65e2e568ac4fbddff  validation-00000-of-00003.parquet
909ad12a378217431548a7f4b66fda163a6def9d21e70844c96449e64206c2dd  validation-00001-of-00003.parquet
a770d03ec95fef58def04cda949d97669b7666caaf174af927856d75684e6fe6  validation-00002-of-00003.parquet
CHECKSUM
)
cd author/masquant
scales=$(find "$work/training" -name mas_parameters.pth -type f -print -quit)
test -s "$scales"
test -s "$work/cmc-rank02.pt"
quant_args=(--model "$model" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 8
    --quantize --LR --rank 0.2 --quant_cmc 0 --n_cali_samples 128 --cali_data_type vision-audio-only
    --seed 2 --limit_multimodal 1.0 --scales_path "$scales" --save_low_rank_adapters "$work/cmc-rank02.pt"
    --output_dir "$work/inference-textvqa")

for variant in bf16 w4a8; do
    args=()
    if [[ "$variant" == w4a8 ]]; then args=("${quant_args[@]}"); fi
    echo "TextVQA $variant pilot"
    "$python" "$root/eval_textvqa_author.py" --variant "$variant" --limit 5 "${args[@]}" > "$root/textvqa-$variant-pilot.log" 2>&1
    echo "TextVQA $variant full validation"
    "$python" "$root/eval_textvqa_author.py" --variant "$variant" "${args[@]}" > "$root/textvqa-$variant-full.log" 2>&1
    test -s "$root/results/author-textvqa-$variant-full/summary.json"
done

echo "Training W4A6 MAS scales"
"$python" main.py --model "$model" --mode train --epochs 2 --wbits 4 --abits 6 --let --loss_multi_modal_mae_alpha \
    --dataset-type text-vision --nsamples 128 --seed 2 --symmetric --group_size 0 \
    --act-scales "$work/Qwen2.5-VL-3B-Instruct-text-vision-128.pt" --output_dir "$a6/training" > "$root/w4a6-train.log" 2>&1
scales=$(find "$a6/training" -name mas_parameters.pth -type f -print -quit)
test -s "$scales"
echo "Building W4A6 CMC and evaluating OCRBench"
EXPERIMENT_LABEL=w4a6-cmc "$python" "$root/run_quant_control.py" --model "$model" --net qwen2.5-vl-3b --mode infer \
    --wbits 4 --abits 6 --quantize --LR --rank 0.2 --quant_cmc 0 --n_cali_samples 128 \
    --cali_data_type vision-audio-only --seed 2 --limit_multimodal 1.0 --scales_path "$scales" \
    --save_white_matrix_path "$a6/white-matrix.pt" --save_low_rank_adapters "$a6/cmc-rank02.pt" \
    --output_dir "$a6/inference" > "$root/w4a6-cmc.log" 2>&1
test -s "$root/results/author-w4a6-cmc-full/summary.json"
echo "All TextVQA and W4A6 evaluations completed"

