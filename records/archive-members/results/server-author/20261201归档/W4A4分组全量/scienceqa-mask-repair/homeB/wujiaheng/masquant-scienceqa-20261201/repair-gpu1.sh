#!/bin/bash
set -eu
cd "/homeC/wujiaheng/masquant-repro"
exec 9>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-1.lock"
flock -x 9
while test -d /proc/1200575 || ! test -f "/homeB/wujiaheng/masquant-scienceqa-20261201/repair-ready.txt"; do sleep 10; done
while test -n "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)" || test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -le 22000; do sleep 10; done
export CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 HF_HOME="/homeC/wujiaheng/masquant-repro/.hf" HF_DATASETS_CACHE="/homeB/wujiaheng/masquant-scienceqa-20261201/datasets-cache" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash "/homeB/wujiaheng/masquant-scienceqa-20261201/run-repair.sh"
