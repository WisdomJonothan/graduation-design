#!/bin/bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
archive="$(dirname "$(dirname "$work")")"
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
locks=/homeB/wujiaheng/masquant-full-groups-20261201
exec 8>>"$work/queue.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# Give the short diagnostic the next available slot.
exec 7>>"$work/../stop-probe/queue.lock"
echo 'Waiting for the short diagnostic queue to release its reservation'
flock 7
exec 7>&-
for seed in seed3 seed2; do
    stage="$work/$seed"
    if [ "$seed" = seed2 ]; then
        prior="$archive/seed2-matched-20261212/postprocess-status.json"
        until [ -f "$work/../experiment-2-replayed-three-arm.json" ]; do
            state=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["state"])' "$prior")
            if [ "$state" = failed ]; then echo 'Seed 2 prior work requires review'; exit 1; fi
            sleep 60
        done
    fi
    for arm in mean-high bt25-high author-high; do
        out="$stage/out-$arm"
        if [ -f "$out/done.json" ]; then continue; fi
        if [ -e "$out" ]; then echo "Review partial run at $out"; exit 1; fi
        echo "Waiting for GPU for $seed $arm"
        while true; do
            ran=0
            for gpu in 3 0 1; do
                exec 9>>"$locks/gpu-$gpu.lock"
                if flock -n 9; then
                    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
                    if [ "$free" -ge 14000 ]; then
                        echo "Starting $seed $arm on GPU $gpu"
                        CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$work/eval_176.py" \
                            --work "$stage" --arm "$arm" --output "$out" >"$stage/$arm.log" 2>&1
                        ran=1
                    fi
                fi
                exec 9>&-
                if [ "$ran" = 1 ]; then break; fi
            done
            if [ "$ran" = 1 ]; then break; fi
            sleep 45
        done
    done
    if [ ! -f "$stage/paired-summary.json" ]; then "$py" "$work/merge.py" "$stage"; fi
done
echo 'Both matched 1000-question comparisons complete'

