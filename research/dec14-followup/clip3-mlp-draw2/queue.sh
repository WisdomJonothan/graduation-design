#!/bin/bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
locks=/homeB/wujiaheng/masquant-full-groups-20261201
exec 8>>"$work/queue.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo 'Waiting for a GPU for the three-projection evaluation'
until [ -s "$work/../dec15-draw2-refit.json" ]; do sleep 20; done
while true; do
    for gpu in 3 0 1; do
        exec 9>>"$locks/gpu-$gpu.lock"
        if flock -n 9; then
            free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            if [ "$free" -ge 14000 ]; then
                echo "Starting clip6 pilot on GPU $gpu"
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

