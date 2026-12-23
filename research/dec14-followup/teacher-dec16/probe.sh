#!/bin/bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
exec 8>>"$work/probe-$1-$2.lock"
flock -n 8 || exit 0
until [ -s "$work/verified.json" ]; do sleep 45; done
while true; do
    for gpu in 3 0 1; do
        exec 9>>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$gpu.lock"
        if flock -n 9; then
            free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            if [ "$free" -ge 14000 ]; then
                echo "Starting shard $1 on GPU $gpu"
                CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$work/student_probe.py" --work "$work/../experiment-2-screening/$1-$2" --arm "$2" --output "$work/probe-$1-$2"
                exit 0
            fi
        fi
        exec 9>&-
    done
    sleep 30
done
