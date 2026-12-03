#!/usr/bin/env bash
set -eu -o pipefail
: "${CUDA_VISIBLE_DEVICES:?Set to the allocated GPU}"
root="$HOME/masquant-repro"
base="/homeB/wujiaheng/masquant-cal7b-20261201"
model="$base/Qwen2.5-VL-7B-Instruct"
python="$root/.venv-fa312/bin/python"
export HF_HOME="$root/.hf" HF_HUB_OFFLINE=1 inference_mode=split_scales PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$root/author/masquant:$root"
cd "$root/author/masquant"
test -s "$model/READY.json"
test -s "$base/verified-inputs.json"
exec 9>"$base/calibration.lock"
flock -n 9 || exit 1
mkdir -p "$base/act-scales"
scales="$base/act-scales/Qwen2.5-VL-7B-Instruct-text-vision-128.pt"
if [ ! -s "$scales" ]; then
    "$python" generate_act_scale_shift.py --model "$model" --nsamples 128 --dataset-type text-vision \
        --cache_dir "$base/cache" --scales-output-path "$base/act-scales" > "$base/activation.log" 2>&1
fi
"$python" main.py --model "$model" --mode train --epochs 2 --wbits 4 --abits 4 --let \
    --loss_multi_modal_mae_alpha --dataset-type text-vision --nsamples 128 --seed 2 --symmetric \
    --group_size 0 --let_lr 0.05 --batch_size 1 --cache_dir "$base/cache" \
    --act-scales "$scales" --output_dir "$base/training" > "$base/train.log" 2>&1
