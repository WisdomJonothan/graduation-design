#!/bin/bash
set -eu
cd /homeB/wujiaheng/masquant-splitq-stage-20261202
project=/homeC/wujiaheng/masquant-repro
locks=/homeB/wujiaheng/masquant-full-groups-20261201
export TMPDIR="$PWD/tmp" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$PWD/SplitQ/src:$PWD/lmms-9c030a5" HF_DATASETS_CACHE="$PWD/task-snapshots"
while :; do
    for gpu in 1 2 3 0; do
        exec 9>"$locks/gpu-$gpu.lock"
        if flock -n 9 && [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 17200 ]; then
            for stage in smoke full; do
                target="$PWD/author-eval-val-$stage"
                if [ -f "$target/run.json" ]; then continue; fi
                test ! -e "$target"
                echo "$(date +%F_%T) SplitQ $stage on GPU $gpu, OCRBench and TextVQA validation"
                flags=()
                if [ "$stage" = smoke ]; then flags=(--limit 16); fi
                CUDA_VISIBLE_DEVICES="$gpu" .eval-venv/bin/python -m splitq.evaluate \
                    --checkpoint "$PWD/author-default-w4a4" --model-path "$project/models/Qwen2.5-VL-3B-Instruct" \
                    --tasks ocrbench,textvqa_val --cache-root "$PWD/task-snapshots" \
                    --output-dir "$target" "${flags[@]}" >"$target.log" 2>&1
            done
            exit 0
        fi
        exec 9>&-
    done
    sleep 12
done
