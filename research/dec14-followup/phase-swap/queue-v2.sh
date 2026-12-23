#!/bin/bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
locks=/homeB/wujiaheng/masquant-full-groups-20261201
exec 8>>"$work/queue.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo 'Waiting for the first missing-question run to begin'
until [ -d "$work/../experiment-2-draw2-extension/seed3/out-mean-high" ]; do sleep 45; done
echo 'Waiting for a GPU for the four-way phase comparison'
while true; do
    for gpu in 3 0 1; do
        exec 9>>"$locks/gpu-$gpu.lock"
        if flock -n 9; then
            free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            if [ "$free" -ge 14000 ]; then
                echo "Starting phase comparison on GPU $gpu"
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$work/run_phase_swap_v2.py" \
                    --output "$work/out-v2" >"$work/run-v2.log" 2>&1
                echo 'Phase comparison complete'
                exit 0
            fi
        fi
        exec 9>&-
    done
    sleep 45
done

