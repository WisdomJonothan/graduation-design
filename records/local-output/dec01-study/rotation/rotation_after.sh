set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
bits="$1"
gpu="$2"
prereq="$3"
study="$PWD/results/w4a4-clip-20261201"
work="/homeB/wujiaheng/masquant-rotation-calA${bits}-20261201"
scales=$(find "$PWD/results/w4a${bits}-work/training" -name mas_parameters.pth -print -quit)
white="$PWD/results/w4a${bits}-work/white-matrix.pt"
if [[ "$bits" == 8 ]]; then
  white="$PWD/author/masquant/white_matrix/white_matrix_$(basename "$(dirname "$scales")")_vision-audio-only.pt"
fi
test -s "$white"
while [[ ! -s "$work/complete.json" || ! -s "$prereq" ]]; do sleep 20; done
# Recheck other users' occupancy after earlier job completes.
while [[ $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) -lt 21200 ]]; do sleep 20; done
export ROT_BUILD_DEVICE=cpu CUDA_VISIBLE_DEVICES="$gpu" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="$PWD/.hf" PYTHONUNBUFFERED=1
.venv-fa312/bin/python rotation_joint.py eval --root "$PWD" --scales "$scales" --white "$white" --work "$work" --output "$study/rotate-calA$bits"
