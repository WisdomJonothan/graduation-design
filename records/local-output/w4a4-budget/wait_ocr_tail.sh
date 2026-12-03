#!/usr/bin/env bash
set -eu

stage=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$stage")
locks=$(dirname "$work")/masquant-full-groups-20261201
project="$HOME/masquant-repro"
p="$project/.venv-fa312/bin/python"
label=full-pooled-ocrbench
export TMPDIR="$work/tmp" HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_CACHE="$work/datasets-cache"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH="$work"
test -s "$stage/tail-plan.json"
if [ ! -s "$stage/tail-eval/done.json" ]; then
    while [ ! -s "$work/$label.done" ]; do
        rows=$(wc -l < "$work/$label.try1/predictions.jsonl")
        if [ "$rows" -gt 710 ]; then exit 0; fi
        for gpu in 0 3 1 2; do
            exec 9>"$locks/gpu-$gpu.lock"
            if flock -n 9; then
                free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
                if [ "$free" -ge 14500 ]; then
                    cap=$((free - 1450))
                    if [ "$cap" -gt 20500 ]; then cap=20500; fi
                    echo "$(date +%F_%T) OCRBench tail 750–999 on GPU $gpu cap $cap MiB"
                    cd "$project"
                    CUDA_VISIBLE_DEVICES="$gpu" "$p" "$stage/complete_ocr_split.py" eval --cap "$cap" \
                        >"$stage/tail-eval.log" 2>&1
                    exec 9>&-
                    break 2
                fi
            fi
            exec 9>&-
        done
        sleep 20
    done
fi
if [ -s "$stage/tail-eval/done.json" ] && [ ! -e "$work/$label.done" ]; then
    CUDA_VISIBLE_DEVICES= "$p" "$stage/complete_ocr_split.py" merge
fi
