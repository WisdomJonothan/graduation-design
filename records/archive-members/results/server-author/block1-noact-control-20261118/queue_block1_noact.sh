set -euo pipefail
cd "$HOME/masquant-repro"
printf 'Waiting for GPU with at least 20000 MiB free\n'
while true; do
 selected=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2>=20000 {gsub(/ /,"",$1);print $1;exit}')
 if [ -n "$selected" ]; then
  export REPRO_GPU="$selected"
  printf 'Selected GPU %s\n' "$selected"
  bash run_block1_noact_retry.sh
  bash run_block1_noact_prefill_retry.sh
  printf 'BLOCK1_CONTROL_COMPLETE\n'
  exit 0
 fi
 sleep 30
done
