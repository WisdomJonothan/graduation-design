set -euo pipefail
cd "$HOME/masquant-repro"
for label in bf16 a4 noact; do
 for cache in 1 0; do
  DECODE_CACHE="$cache" bash "run_fixed_$label.sh" > "results/fixed-prefix-$label-cache$cache-20261130.log" 2>&1
 done
done
printf 'COMPLETE\n' > results/fixed-prefix-controls-completed-20261130.txt
