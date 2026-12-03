set -euo pipefail
cd ~/masquant-repro
w=/homeB/wujiaheng/masquant-rotation-bound7-calA4-20261201
while [[ ! -s "$w/complete.json" ]]; do
 if ! kill -0 512650 2>/dev/null; then echo "build stopped" >&2; exit 1; fi
 sleep 15
done
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
exec .venv-fa312/bin/python "$w/check_real_inputs.py"
