set -euo pipefail
cd "$HOME/masquant-repro"
study="$PWD/results/w4a4-clip-20261201"
while kill -0 3750556 2>/dev/null && [ ! -s "$study/split/summary.json" ]; do sleep 20; done
test -s "$study/split/summary.json"
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=3 DECODE_CACHE=1 EOS_BIAS=0 HF_HOME="$PWD/.hf" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv-fa312/bin/python clip_bf_reference.py > "$study/bf16.log" 2>&1
.venv-fa312/bin/python clip_audit.py "$study"
