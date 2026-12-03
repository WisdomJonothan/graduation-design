set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
export CUDA_VISIBLE_DEVICES=3 inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1 PYTHONPATH="$root"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
scales=$(find "$root/results/w4a4-work/training" -name mas_parameters.pth -print -quit)
cd author/masquant
"$root/.venv-fa312/bin/python" "$root/probe_range_gradient16.py" --model "$root/models/Qwen2.5-VL-3B-Instruct" --mode train --epochs 1 --wbits 4 --abits 4 --let --loss_multi_modal_mae_alpha --dataset-type text-vision --nsamples 128 --seed 2 --batch_size 1 --let_lr 0.05 --symmetric --group_size 0 --resume "$scales" --act-scales "$root/results/w4a8-work/Qwen2.5-VL-3B-Instruct-text-vision-128.pt" --output_dir "$root/results/a4-range-gradient16-${RANGE_GRAD_MODE}-runtime-20261118"
