set -eu
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
exec 8>>pilot.lock
flock -n 8 || exit 0
test -s pairs.pt
echo waiting
for round in {1..1440};do
 for g in 3 0 1;do
  exec 9>>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$g.lock"
  if flock -n 9 && [ "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 23000 ] && [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ];then
   export CUDA_VISIBLE_DEVICES=$g
   echo "$(date) GPU $g"
   "$py" -u pilot.py bf
   "$py" -u pilot_quant.py --work "$PWD/input-0" --arm mean --output "$PWD/pilot_loader"
   "$py" -u pilot.py score
   exit
  fi
  exec 9>&-
 done
 sleep 30
done
exit 2
