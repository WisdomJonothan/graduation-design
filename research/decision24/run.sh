set -eu
g=$1
exec 9>>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$g.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=$g HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
case $g in 0) m=rank;; 1) m=gate;; 3) m=ocr;; *) exit 2;; esac
for i in {0..9} long; do
 if [ "$m" = ocr ];then i=ocr; o=ocrgate-solo;else o=$m-$i;fi
 until [ "$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 23000 ] && [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ];do sleep 30;done
 if [ ! -s "$o/diagnostic-summary.json" ];then
 test ! -e "$o"
 "$py" -u "$PWD/$m.py" --work "$PWD/input-$i" --arm mean --output "$PWD/$o"
 fi
 if [ "$m" = ocr ];then break;fi
done
