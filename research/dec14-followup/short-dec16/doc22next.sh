#!/bin/bash
set -eu
cd "$(dirname "$0")"
mode=$1
group=$2
arm=$3
id=$mode-$group-$arm
exec 8>>"$id.lock"
flock -n 8 || exit 0
test -s verified.json
until test -s "rank17-fit.json"; do sleep 20; done
while [ "$(pgrep -u "$USER" -fc '^bash only18[.]sh ' || true)" -gt 3 ];do sleep 45;done
while pgrep -u "$USER" -f '^bash retry18[.]sh ' >/dev/null;do sleep 30;done
entry=doc18
[[ "$mode" =~ ^doc(gate)$ ]]
if [ "$mode" = free ];then
 entry=free_probe
 until test -s "probe-$group-$arm/diagnostic-summary.json";do sleep 30;done
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
for attempt in 1 2 3;do
 test ! -s "$id/diagnostic-summary.json" || exit 0
 test ! -s "$id/diagnostic.jsonl" || exit 2
 while true;do
 for gpu in 3 1 0; do
 exec 9>>"/homeB/wujiaheng/masquant-full-groups-20261201/gpu-$gpu.lock"
 wait_s=0; if [ "$gpu" = 3 ];then wait_s=8;fi
 if flock -w "$wait_s" 9;then
 enough(){ test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 23000; }
 if enough && sleep 8 && enough;then
 echo "$(date) $id GPU $gpu attempt $attempt"
 if test -d "$id" && test "$(ls -A "$id")" = evaluation-plan.json;then mv -T "$id" "$id-loader-$(date +%s)";fi
 log="$id-try$attempt.log"
 if CUDA_VISIBLE_DEVICES="$gpu" "$py" -u "$PWD/$entry.py" --work "$PWD/only18-inputs/$group-$arm" --arm "$arm" --output "$PWD/$id" >"$log" 2>&1;then test -s "$id/diagnostic-summary.json";exit;fi
 exec 9>&-
 grep -q 'OutOfMemoryError' "$log" || exit 1
 sleep 90
 break 2
 fi
 fi
 exec 9>&-
 done
 sleep 0.2
 done
done
exit 1
