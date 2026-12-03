#!/usr/bin/env bash
set -euo pipefail
work=/homeB/wujiaheng/masquant-cal7b-20261201
study="$work/bound7"
project="$HOME/masquant-repro"
python="$project/.venv-fa312/bin/python"
exec 8>"$study/pipeline.lock"
flock -n 8 || exit 0
# infer_mas creates cmc.pt only after it has finished saving the whitening factors.
while [[ ! -s "$work/cmc.pt" ]]; do sleep 30; done
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="$project/.hf" HF_HUB_OFFLINE=1
export ROT_BUILD_DEVICE=cpu
if [[ ! -s "$study/complete.json" ]]; then
    "$python" "$study/prepare.py" >"$study/prepare.log" 2>&1
    "$python" "$study/rotation_bounded.py" build --root "$project" --scales "$study/mas_parameters.pth" \
        --white "$work/white.pt" --work "$study" >"$study/build.log" 2>&1
fi
while [[ ! -s "$work/native-textvqa128/summary.json" ]]; do sleep 30; done
exec 7>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-3.lock"
flock 7
while [[ -n "$(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader,nounits)" ]] || [[ "$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 22500 ]]; do
    sleep 30
done
export CUDA_VISIBLE_DEVICES=3 HF_DATASETS_CACHE="$work/datasets-cache"
export STUDY_QUESTION_PLAN=/homeB/wujiaheng/masquant-replication128-20261201/plan.json
if [[ ! -s "$work/bound7-textvqa128/summary.json" ]]; then
    "$python" "$study/rotation_bounded.py" eval --root "$project" --scales "$study/mas_parameters.pth" \
        --white "$work/white.pt" --work "$study" --output "$work/bound7-textvqa128" > "$study/eval.log" 2>&1
fi
