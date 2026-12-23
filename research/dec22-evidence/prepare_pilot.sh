#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
if [ ! -f pilot32-co256.cache ]; then
 "$py" -u /homeB/wujiaheng/masquant-draw2-20261205/build_draw2_cache.py --start 256 --n 32 --out pilot32-co256.cache
fi
"$py" -u prefix_inputs.py
