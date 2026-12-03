#!/usr/bin/env bash
set -eu

stage=$(cd "$(dirname "$0")" && pwd)
work=$(dirname "$stage")
groups=$(dirname "$work")/masquant-full-groups-20261201
project="$HOME/masquant-repro"
python="$project/.venv-fa312/bin/python"
method="$1"
case "$method" in
    group64-text|group64-modal) ;;
    *) exit 2 ;;
esac
target="$stage/$method"
test -s "$stage/data/plan.json"
test -s "$stage/data/page-sample.parquet"
test -s "$stage/source-checksums.sha256"
(cd "$stage" && sha256sum --check source-checksums.sha256)
if [ ! -s "$target/done.json" ]; then
    test ! -e "$target"
    while :; do
        for gpu in 2 0 3 1; do
            exec 9>"$groups/gpu-$gpu.lock"
            if flock -n 9; then
                free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
                if [ "$free" -ge 17200 ]; then
                    cap=$((free - 1450))
                    if [ "$cap" -gt 20500 ]; then cap=20500; fi
                    echo "$(date +%F_%T) DocVQA $method GPU $gpu cap $cap MiB"
                    cd "$project"
                    CUDA_VISIBLE_DEVICES="$gpu" HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 \
                    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_DATASETS_CACHE="$work/datasets-cache" \
                    TMPDIR="$work/tmp" PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH="$work" \
                    "$python" -u "$stage/eval_budget.py" --work "$work" --fit-dir fit-population \
                        --method "$method" --dataset docvqa --docvqa "$stage/data" --output "$target" \
                        --gpu-cap-mib "$cap" --fast-decode
                    exec 9>&-
                    break 2
                fi
            fi
            exec 9>&-
        done
        sleep 30
    done
fi

exec 8>"$stage/docvqa-audit.lock"
flock 8
if [ -s "$stage/group64-text/done.json" ] && [ -s "$stage/group64-modal/done.json" ] &&
    [ ! -e "$stage/docvqa-paired.json" ]; then
    PYTHONPATH="$work" OMP_NUM_THREADS=2 "$python" "$stage/audit_docvqa.py" "$stage"
fi
