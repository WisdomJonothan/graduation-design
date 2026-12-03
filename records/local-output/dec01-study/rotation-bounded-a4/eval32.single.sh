set -euo pipefail
cd ~/masquant-repro
w=/homeB/wujiaheng/masquant-rotation-bound7-calA4-20261201
test -s "$w/complete.json"
: "${CUDA_VISIBLE_DEVICES:?Select available GPU}"
export ROT_BUILD_DEVICE=cpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 HF_HOME="$PWD/.hf"
exec "$PWD/.venv-fa312/bin/python" "$w/rotation_bounded.py" eval --root "$PWD" --scales "$w/mas_parameters.pth" --white "$PWD/results/w4a4-work/white-matrix.pt" --work "$w" --output "$PWD/results/w4a4-clip-20261201/rotate-calA4-bound7"
