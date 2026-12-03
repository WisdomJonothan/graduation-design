set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
export CUDA_VISIBLE_DEVICES=3 inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1 PYTHONPATH="$root"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for mode in baseline detached; do
 RANGE_GRAD_MODE="$mode" bash run_short32_train.sh > "results/a4-short32-$mode-train.log" 2>&1
done
cd author/masquant
for mode in baseline detached; do
 work="$root/results/a4-short32-$mode-20261118"
 "$root/.venv-fa312/bin/python" "$root/eval_short32_$mode.py" --variant "w4a4-short32-$mode" --limit 16 \
 --model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 4 --quantize --LR --rank 0.2 --quant_cmc 0 --n_cali_samples 128 --cali_data_type vision-audio-only --seed 2 \
 --scales_path "$work/mas_parameters.pth" --save_white_matrix_path "$work/white-matrix.pt" --save_low_rank_adapters "$work/cmc-rank02.pt" --output_dir "$work/inference" > "$work/generation.log" 2>&1
done
printf 'ALL_COMPLETE\n' > "$root/results/a4-short32-all-completed.txt"
