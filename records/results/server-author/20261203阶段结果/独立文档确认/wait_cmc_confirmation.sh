#!/bin/bash
set -eu
cd /homeB/wujiaheng/masquant-budget-20261202/cmc-docvqa-stage
stage=$PWD
work=$(dirname "$stage")
project="$HOME/masquant-repro"
p="$project/.venv-fa312/bin/python"
while [ ! -s "$work/adaptive-full-stage/adaptive-full-paired.json" ]; do sleep 30; done
if ! python3 -c 'import json,sys;sys.exit(not json.load(open("../adaptive-full-stage/adaptive-full-paired.json"))["improvement_gate"])'; then
    echo 'The full-set gain is below its registered threshold; confirmation remains frozen.'
    exit 0
fi
method="$1"
case "$method" in uniform|fitted) ;; *) exit 2 ;; esac
while [ ! -s "$stage/$method/done.json" ]; do
    test ! -e "$stage/$method"
    for gpu in 1 3 0 2; do
        (
            flock -n 9 || exit 12
            free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            [ "$free" -ge 19000 ] || exit 12
            cap=$((free-1450)); if [ "$cap" -gt 20500 ]; then cap=20500; fi
            extra=()
            if [ "$method" = fitted ]; then extra=(--rank-map "$work/rank-fast-stage/adaptive-rank-replay.json"); fi
            echo "$(date +%F_%T) CMC independent confirmation $method on GPU $gpu"
            CUDA_VISIBLE_DEVICES="$gpu" HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 TMPDIR="$work/tmp" OMP_NUM_THREADS=4 \
            HF_DATASETS_CACHE="$work/datasets-cache" PYTHONPATH="$work" PYTORCH_ALLOC_CONF=expandable_segments:True \
            "$p" "$stage/eval_budget.py" --work "$work" --fit-dir fit-population --method group64-modal --rank .05 \
                --dataset docvqa --docvqa "$stage/data" --output "$stage/$method" --gpu-cap-mib "$cap" --fast-decode "${extra[@]}"
        ) 9>"$work/../masquant-full-groups-20261201/gpu-$gpu.lock" && rc=0 || rc=$?
        if [ "$rc" -eq 12 ]; then continue; fi
        [ "$rc" -eq 0 ] || exit "$rc"
        break
    done
    if [ ! -s "$stage/$method/done.json" ]; then sleep 25; fi
done
exec 8>"$stage/confirmation-audit.lock"
flock 8
if [ -s uniform/done.json ] && [ -s fitted/done.json ] && [ ! -e cmc-docvqa-paired.json ]; then
    PYTHONPATH="$work" OMP_NUM_THREADS=2 "$p" audit_cmc_docvqa.py "$stage"
fi
