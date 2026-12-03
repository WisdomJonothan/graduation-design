#!/bin/bash
set -euo pipefail
cd /homeB/wujiaheng/masquant-budget7b-20261202
work=$PWD
parent=$(dirname "$work")
prior="$parent/masquant-cal7b-20261201"
project="$HOME/masquant-repro"
author="$project/author/masquant"
model="$prior/Qwen2.5-VL-7B-Instruct"
cache="$prior/cache/dataloader_Qwen2.5-VL-7B-Instruct_text-vision_128.cache"
scales_init="$prior/act-scales/Qwen2.5-VL-7B-Instruct-text-vision-128.pt"
decision="$parent/masquant-budget-20261202/full-primary-decision.json"
locks="$parent/masquant-full-groups-20261201"
plan="$parent/masquant-replication128-20261201/plan.json"
python="$project/.venv-fa312/bin/python"
export TMPDIR="$work/tmp" HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_CACHE="$work/datasets-cache"
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export inference_mode=split_scales
while [ ! -s "$decision" ]; do sleep 90; done
if ! python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$decision"; then
  echo "3B full comparison did not meet the registered transfer threshold"
  exit 0
fi
test -s "$model/READY.json"
test -s "$prior/verified-inputs.json"
test -s "$cache"
test -s "$scales_init"
[ "$(df --output=avail -BG "$work" | tail -1 | tr -dc "0-9")" -ge 45 ]
echo "3B transfer threshold verified"
use_gpu() {
  local stage=$1; shift
  local cap gpu result used
  while true; do
    for gpu in 2 0 1 3; do
      (
        flock -n 9 || exit 12
        used=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
        [ -z "$used" ] || exit 12
        cap=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        [ "$cap" -ge 22500 ] || exit 12
        echo "$(date +%F_%T) 7B $stage GPU $gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "$@" >"$work/$stage.log" 2>&1
      ) 9>"$locks/gpu-$gpu.lock" && result=0 || result=$?
      if [ "$result" -ne 12 ]; then return "$result"; fi
    done
    sleep 30
  done
}
if ! find "$work/training" -name mas_parameters.pth -print -quit 2>/dev/null | grep -q .; then
  cd "$author"
  use_gpu train-a8 "$python" main.py --model "$model" --mode train --epochs 2 --wbits 4 --abits 8 --let \
    --loss_multi_modal_mae_alpha --dataset-type text-vision --nsamples 128 --seed 2 --symmetric \
    --group_size 0 --let_lr .05 --batch_size 1 --cache_dir "$prior/cache" \
    --act-scales "$scales_init" --output_dir "$work/training"
  cd "$work"
fi
mapfile -t trained < <(find "$work/training" -name mas_parameters.pth -type f)
[ "${#trained[@]}" -eq 1 ]
if [ ! -s "$work/mapping.pt" ]; then
  use_gpu cmc-and-order "$python" "$work/prepare_7b_a8.py" --work "$work" --model "$model" \
    --scales "${trained[0]}" --cache "$cache"
fi
if [ ! -s "$work/traces/sample-127.pt" ]; then
  use_gpu traces "$python" "$work/capture_projection_inputs.py" --root "$project" --model "$model" \
    --cache "$cache" --output "$work/traces" --gpu-cap-mib 21000
fi
if [ ! -s "$work/fit-population/widths.json" ]; then
  CUDA_VISIBLE_DEVICES= "$python" "$work/fit_widths.py" --traces "$work/traces" --mapping "$work/mapping.pt" \
    --scales "${trained[0]}" --population-weighted --output "$work/fit-population" >"$work/fit-population.log" 2>&1
fi
for mode in modality_equal pooled; do
  if [ ! -s "$work/$mode-128/done.json" ]; then
    use_gpu "$mode-128" "$python" "$work/eval_budget.py" --work "$work" --method "$mode" --fit-dir fit-population \
      --scales "${trained[0]}" --cmc "$work/cmc.pt" --mapping "$work/mapping.pt" --dataset textvqa \
      --plan "$plan" --output "$work/$mode-128" --gpu-cap-mib 21700 --verify
  fi
done
echo "7B paired 128-question transfers complete"
