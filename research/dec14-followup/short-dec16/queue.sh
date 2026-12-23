#!/bin/bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
exec 8>>"$work/shard-$1.lock"
flock -n 8 || exit 0
while true; do
    for gpu in 3 0 1; do
        exec 9>>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$gpu.lock"
        if flock -n 9; then
            free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            if [ "$free" -ge 12500 ]; then
                echo "Starting shard $1 on GPU $gpu"
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$work/teacher.py" "$1"
                exit 0
            fi
        fi
        exec 9>&-
    done
    sleep 30
done
