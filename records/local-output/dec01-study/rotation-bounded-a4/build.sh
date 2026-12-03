set -euo pipefail
cd ~/masquant-repro
r=$PWD
w=/homeB/wujiaheng/masquant-rotation-bound7-calA4-20261201
export CUDA_VISIBLE_DEVICES='' ROT_BUILD_DEVICE=cpu OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
if [[ ! -e "$w/rotation_bounded.py" ]]; then "$r/.venv-fa312/bin/python" "$w/prepare.py"; fi
exec nice -n 8 "$r/.venv-fa312/bin/python" "$w/rotation_bounded.py" build --root "$r" --scales "$w/mas_parameters.pth" --white "$r/results/w4a4-work/white-matrix.pt" --work "$w"
