#!/usr/bin/env bash
set -euo pipefail
root="${MAS_ROOT:-$HOME/masquant-repro}"
code="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="$root/.venv-fa312/bin/python"
scales="${ROT_SCALES:-$(find "$root/results/w4a4-work/training" -name mas_parameters.pth -print -quit)}"
white="${ROT_WHITE:-$root/results/w4a4-work/white-matrix.pt}"
work="${ROT_WORK:-/homeB/wujiaheng/masquant-rotation-a4-20261201}"
output="${ROT_OUTPUT:-$root/results/rotation-a4-textvqa32-20261201}"
export inference_mode=split_scales DECODE_CACHE=1 EOS_BIAS=0 PYTHONUNBUFFERED=1
export HF_HOME="$root/.hf"
# Caller selects CUDA_VISIBLE_DEVICES only after checking availability.
: "${CUDA_VISIBLE_DEVICES:?Set an available GPU explicitly}"
"$python" "$code/rotation_probe.py" --self-test
"$python" "$code/rotation_full.py" build --root "$root" --scales "$scales" --white "$white" --work "$work"
"$python" "$code/rotation_full.py" eval --root "$root" --scales "$scales" --white "$white" --work "$work" --output "$output"
