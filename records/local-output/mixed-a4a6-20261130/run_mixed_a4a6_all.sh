set -uo pipefail
cd "$HOME/masquant-repro"
pids=()
for gpu in 0 1 2; do
 count=$((9*(gpu+1)))
 REPRO_GPU="$gpu" DECODE_CACHE=1 ACT_PROBE=6 A4_BLOCKS="$count" bash run_mixed_a4a6.sh >"results/mixed-a4a6-$count-20261130.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
 wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
python3 audit_mixed_a4a6.py
