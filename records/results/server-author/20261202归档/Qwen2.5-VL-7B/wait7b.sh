#!/usr/bin/env bash
set -euo pipefail
work=/homeB/wujiaheng/masquant-cal7b-20261201
project="$HOME/masquant-repro"
gpu=3
exec 8>"$work/pipeline.lock"
flock -n 8 || exit 0
while [[ ! -s "$work/Qwen2.5-VL-7B-Instruct/READY.json" ]] || [[ "$(ps -p 1200605 -o args= || true)" == *full_strict_worker.py* ]]; do
    sleep 30
done
exec 7>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$gpu.lock"
flock 7
while [[ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || [[ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 22500 ]]; do
    sleep 30
done
export CUDA_VISIBLE_DEVICES="$gpu" HF_HOME="$project/.hf" HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE="$work/datasets-cache" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
cd "$project"
if [[ ! -s "$work/bf16-textvqa128/summary.json" ]]; then
    .venv-fa312/bin/python "$work/run_7b_validation.py" bf16 > "$work/bf16.log" 2>&1
fi
if [[ -z "$(find "$work/training" -name mas_parameters.pth -print -quit 2>/dev/null || true)" ]]; then
    bash "$work/calibrate7b.sh"
fi
if [[ ! -s "$work/native-textvqa128/summary.json" ]]; then
    .venv-fa312/bin/python "$work/run_7b_validation.py" native > "$work/native.log" 2>&1
fi
