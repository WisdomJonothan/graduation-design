set -uo pipefail
cd "$HOME/masquant-repro"
pids=()
for gpu in 0 1 2 3; do
 bias=$((2*(gpu/2)))
 part=$((gpu%2))
 REPRO_GPU="$gpu" DECODE_CACHE=1 MODEL_GROUP=a6 EOS_BIAS="$bias" DATA_PART="$part" bash run_full_a6_eos.sh >"results/full-a6-eos-$bias-part$part-20261130.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
 wait "$pid" || failed=1
done
if ((failed)); then
 printf 'A partition failed. Preserve completed partitions for recovery.\n'
 exit 1
fi
python3 audit_full_a6_eos.py
