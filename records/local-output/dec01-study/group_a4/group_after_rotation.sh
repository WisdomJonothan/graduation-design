set -euo pipefail
cd "$HOME/masquant-repro"
study="$PWD/results/w4a4-clip-20261201"
work=/homeB/wujiaheng/masquant-group64-20261201
mkdir -p "$work"
while kill -0 3754416 2>/dev/null && [[ ! -s "$study/rotate-calA4/summary.json" ]]; do sleep 20; done
while [[ $(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits) -lt 21200 ]]; do sleep 20; done
export CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 HF_HOME="$PWD/.hf" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv-fa312/bin/python run_group_a4.py cpu-test --mapping "$work/mapping.pt"
.venv-fa312/bin/python run_group_a4.py calibrate --mapping "$work/mapping.pt" > "$work/calibration.log" 2>&1
for method in per-token group64 shared modal; do
  .venv-fa312/bin/python run_group_a4.py evaluate --variant "$method" --mapping "$work/mapping.pt" --output "$study/calA8-$method" > "$work/$method.log" 2>&1
done
