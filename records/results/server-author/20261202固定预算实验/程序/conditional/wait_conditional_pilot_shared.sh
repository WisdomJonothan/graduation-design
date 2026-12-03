#!/usr/bin/env bash
set -eu

stage=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$stage")
groups=$(dirname "$work")/masquant-full-groups-20261201
project="$HOME/masquant-repro"
python="$project/.venv-fa312/bin/python"
plan="$(dirname "$work")/masquant-replication128-20261201/plan.json"
target="$stage/textvqa-128.try1"
evaluation="$stage/conditional-widths.json"
splitq_pid=${1:-}

free_memory() {
    nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits
}

evaluate() {
    local gpu="$1" cap="$2"
    cd "$project"
    CUDA_VISIBLE_DEVICES="$gpu" HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_DATASETS_CACHE="$work/datasets-cache" \
    TMPDIR="$work/tmp" PYTORCH_ALLOC_CONF=expandable_segments:True \
    exec "$python" -u "$stage/eval_budget.py" --work "$work" --fit-dir fit-population \
        --method conditional --conditional-widths "$evaluation" --dataset textvqa \
        --plan "$plan" --output "$target" --gpu-cap-mib "$cap" --verify --fast-decode
}

test -s "$evaluation"
if [ ! -s "$target/done.json" ]; then
    test ! -e "$target"
    while :; do
        for gpu in 0 2 1 3; do
            exec 9>"$groups/gpu-$gpu.lock"
            if flock -n 9; then
                free=$(free_memory "$gpu")
                if [ "$free" -ge 11500 ]; then
                    cap=$((free - 1400))
                    if [ "$cap" -gt 12800 ]; then cap=12800; fi
                    echo "$(date +%F_%T) Starting the 128-image pilot on GPU $gpu, cap $cap MiB"
                    (evaluate "$gpu" "$cap")
                    exec 9>&-
                    break 2
                fi
            fi
            exec 9>&-
        done
        if [ -n "$splitq_pid" ] && [ -O "/proc/$splitq_pid" ] &&
            grep -qzFx run_splitq_default.py "/proc/$splitq_pid/cmdline" 2>/dev/null; then
            exec 9>"$groups/gpu-1-extra.lock"
            if flock -n 9; then
                free=$(free_memory 1)
                if [ "$free" -ge 14500 ] && [ "$free" -lt 16500 ]; then
                    echo "$(date +%F_%T) Starting the 128-image pilot on shared GPU 1, cap 10100 MiB"
                    evaluate 1 10100 &
                    child=$!
                    while kill -0 "$child" 2>/dev/null; do
                        if [ "$(free_memory 1)" -lt 1700 ]; then
                            printf 'Paused this evaluation to release shared GPU memory\n'
                            kill -TERM "$child" 2>/dev/null || true
                            break
                        fi
                        sleep 4
                    done
                    wait "$child"
                    exec 9>&-
                    break
                fi
            fi
            exec 9>&-
        fi
        sleep 25
    done
fi

if [ ! -s "$stage/conditional-textvqa-128-paired.json" ]; then
    PYTHONPATH="$work" "$python" "$stage/audit_modal_width_pilot.py" \
        "$work" "$target" "$stage/conditional-textvqa-128-paired.json"
fi
