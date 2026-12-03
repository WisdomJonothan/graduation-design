set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"; bits="$1"
work="/homeB/wujiaheng/masquant-rotation-calA${bits}-20261201"
mkdir -p "$work"
scales=$(find "$root/results/w4a${bits}-work/training" -type f -name mas_parameters.pth -print -quit)
white="$root/results/w4a${bits}-work/white-matrix.pt"
if [[ "$bits" == 8 ]]; then
  run_name=$(basename "$(dirname "$scales")")
  white="$root/author/masquant/white_matrix/white_matrix_${run_name}_vision-audio-only.pt"
fi
test -s "$white"
export ROT_BUILD_DEVICE=cpu OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
nice -n 8 .venv-fa312/bin/python rotation_joint.py build --root "$root" --scales "$scales" --white "$white" --work "$work"
