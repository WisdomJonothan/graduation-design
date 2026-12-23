#!/bin/bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
locks=/homeB/wujiaheng/masquant-full-groups-20261201
exec 8>>"$work/queue.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for arm in mean bt25 author; do
    out="$work/v2-$arm"
    if [ -f "$out/verified.json" ]; then continue; fi
    if [ -e "$out" ]; then echo "Review existing output for $arm before retrying"; exit 1; fi
    echo "Waiting for available GPU for $arm"
    while true; do
        ran=0
        for gpu in 0 1 3; do
            exec 9>>"$locks/gpu-$gpu.lock"
            if flock -n 9; then
                free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
                if [ "$free" -ge 14000 ]; then
                    echo "Starting $arm on GPU $gpu"
                    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$work/run_diagnostic_v2.py" --work "$work" --arm "$arm" --output "$out" >"$work/v2-$arm.log" 2>&1
                    "$py" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); d=json.loads((p/"done.json").read_text()); assert d["verified"] and d["questions"]==24; (p/"verified.json").write_text(json.dumps(d))' "$out"
                    ran=1
                fi
            fi
            exec 9>&-
            if [ "$ran" = 1 ]; then break; fi
        done
        if [ "$ran" = 1 ]; then break; fi
        sleep 30
    done
done
"$py" "$work/summarize_v2.py"
echo "Stop probe complete"

