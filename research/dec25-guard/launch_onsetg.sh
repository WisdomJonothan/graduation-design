#!/bin/bash
set -u
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
cd /homeB/wujiaheng/b0-recovery-1224
run_one() {
  g=$1; i=$2; out=onsetg-$i
  export CUDA_VISIBLE_DEVICES=$g HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
  exec 9>>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$g.lock"
  flock -n 9 || { echo "gpu-$g busy"; exit 1; }
  test ! -e "$out" || { echo "$out exists"; exit 1; }
  "$py" -u rank.py --work "input-$i" --arm onset --output "$out"
}
run_one "$1" "$2"
