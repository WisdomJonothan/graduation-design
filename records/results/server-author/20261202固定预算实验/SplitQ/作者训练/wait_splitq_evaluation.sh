#!/bin/bash
set -eu
cd /homeB/wujiaheng/masquant-splitq-stage-20261202
locks=/homeB/wujiaheng/masquant-full-groups-20261201
project=/homeC/wujiaheng/masquant-repro
export TMPDIR="$PWD/tmp" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export HF_HOME="$project/.hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$PWD/SplitQ/src:$PWD/lmms-9c030a5" HF_DATASETS_CACHE="$PWD/task-snapshots"
while ! python3 -c 'import json; import pathlib; p=pathlib.Path("author-default-w4a4/manifest.json"); assert p.exists() and json.loads(p.read_text())["complete"]' 2>/dev/null; do
  if ! pgrep -u "$(id -u)" -f '^.venv/bin/python run_splitq_default.py$' >/dev/null; then
    echo "Default calibration ended before checkpoint completion"; exit 1
  fi
  sleep 120
done
for stage in smoke full; do
  target="$PWD/author-eval-$stage"
  if [ -f "$target/run.json" ]; then continue; fi
  while true; do
    ran=0
    for gpu in 1 0 2 3; do
      (
        flock -n 9 || exit 12
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        [ "$free" -ge 15600 ] || exit 12
        test ! -e "$target" || exit 4
        echo "$(date +%F_%T) SplitQ $stage evaluation on GPU $gpu"
        args=()
        if [ "$stage" = smoke ]; then args=(--limit 16); fi
        CUDA_VISIBLE_DEVICES="$gpu" .eval-venv/bin/python -m splitq.evaluate \
          --checkpoint "$PWD/author-default-w4a4" --model-path "$project/models/Qwen2.5-VL-3B-Instruct" \
          --tasks ocrbench,textvqa --cache-root "$PWD/task-snapshots" \
          --output-dir "$target" "${args[@]}" >"$target.log" 2>&1
      ) 9>"$locks/gpu-$gpu.lock" && rc=0 || rc=$?
      if [ "$rc" -eq 12 ]; then continue; fi
      [ "$rc" -eq 0 ] || exit "$rc"
      ran=1
      break
    done
    if [ "$ran" -eq 1 ]; then break; fi
    sleep 30
  done
done
