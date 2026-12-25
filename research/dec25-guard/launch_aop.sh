#!/bin/bash
set -u
# usage: launch_aop.sh <gpu> <input_idx> <out_name> <bits> [pos]
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
cd /homeB/wujiaheng/b0-recovery-1224
g=$1; i=$2; out=$3; bits=$4; pos=${5:-onset}
export CUDA_VISIBLE_DEVICES=$g HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
exec 9>>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$g.lock"
flock -n 9 || { echo "gpu-$g busy"; exit 1; }
test ! -e "$out" || { echo "$out exists"; exit 1; }
"$py" -u aop.py --work "input-$i" --arm mean --output "$out" --bits "$bits" --pos "$pos"
