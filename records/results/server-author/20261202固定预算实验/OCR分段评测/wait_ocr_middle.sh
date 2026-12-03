#!/usr/bin/env bash
set -eu

stage=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$stage")
locks=$(dirname "$work")/masquant-full-groups-20261201
project="$HOME/masquant-repro"
p="$project/.venv-fa312/bin/python"
parent="$work/full-pooled-ocrbench.try1/predictions.jsonl"
export TMPDIR="$work/tmp" HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_CACHE="$work/datasets-cache"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH="$work"
test -s "$stage/middle-plan.json"
while [ ! -s "$work/full-pooled-ocrbench.done" ]; do
    if [ "$(wc -l <"$parent")" -gt 710 ]; then exit 0; fi
    if [ -s "$stage/tail-eval/done.json" ]; then
        for gpu in 0 3 1 2; do
            exec 9>"$locks/gpu-$gpu.lock"
            if flock -n 9 && [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 22500 ]; then
                echo "$(date +%F_%T) OCRBench high-resolution rows 700–749 on GPU $gpu"
                CUDA_VISIBLE_DEVICES="$gpu" "$p" "$stage/complete_ocr_split.py" eval --cap 20500 --segment middle \
                    >"$stage/middle-eval.log" 2>&1
                exit 0
            fi
            exec 9>&-
        done
    fi
    sleep 8
done
