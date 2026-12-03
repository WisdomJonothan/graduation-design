#!/bin/bash
set -eu
work=/homeB/wujiaheng/masquant-cal7b-20261201
project=$HOME/masquant-repro
cd "$work"
lock=/homeB/wujiaheng/masquant-full-groups-20261201/gpu-2.lock
exec 9>"$lock"
echo "$(date +%F_%T) waiting for the original GPU 2 evaluator to release its slot"
while true; do
  flock 9
  test -s bound7-ocr1000/summary.json
  if [ ! -s bound7-ocr1000/failures.jsonl ]; then echo "1,000 rows, zero failures"; exit 0; fi
  used=$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader,nounits)
  cap=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)
  if [ -z "$used" ] && [ "$cap" -ge 22500 ]; then
    echo "$(date +%F_%T) starts selective 7B retry on GPU 2"
    export CUDA_VISIBLE_DEVICES=2 HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_CACHE="$work/datasets-cache"
    export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 TMPDIR=/homeB/wujiaheng/masquant-budget-20261202/tmp
    cd "$project"
    exec .venv-fa312/bin/python "$work/repair_ocr7b.py" --work "$work" --project "$project"
  fi
  flock -u 9
  sleep 20
done
