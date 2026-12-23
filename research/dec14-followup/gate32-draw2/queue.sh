#!/bin/bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
locks=/homeB/wujiaheng/masquant-full-groups-20261201
exec 8>>"$work/queue.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo 'Waiting for a GPU for the three-projection evaluation'

while true; do
    for gpu in 3 0 1; do
        exec 9>>"$locks/gpu-$gpu.lock"
        if flock -n 9; then
            free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            if [ "$free" -ge 14000 ]; then
                echo "Capturing 64 calibration images on GPU $gpu"
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$work/../capture_experiment5.py" --device cuda --positions 8 --samples 64 --cache "/homeB/wujiaheng/masquant-draw2-20261205/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache" --output "$work/traces" >"$work/capture.log" 2>&1
                echo "Fitting on 32 images and checking on 32 held-out images"
                "$py" -u "$work/../dec15_draw2_32.py" >"$work/fit.log" 2>&1
                echo "Starting gate-only 128 evaluation on GPU $gpu"
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$work/eval_clip.py" --work "$work" --arm mean \
                    --output "$work/out-v1" >"$work/run-v1.log" 2>&1
                echo 'Three-projection evaluation complete'
                exit 0
            fi
        fi
        exec 9>&-
    done
    sleep 45
done

