set -uo pipefail
cd "$HOME/masquant-repro"
REPRO_GPU=0 DECODE_CACHE=1 ACT_PROBE=6 bash run_activation_bits.sh >results/activation-bits-6-20261130.log 2>&1 &
a6=$!
REPRO_GPU=1 DECODE_CACHE=1 ACT_PROBE=8 bash run_activation_bits.sh >results/activation-bits-8-20261130.log 2>&1 &
a8=$!
REPRO_GPU=2 DECODE_CACHE=1 ACT_PROBE=bf16 PROBE_VARIANT=bf16 bash run_activation_bits.sh >results/activation-bits-bf16-20261130.log 2>&1 &
ref=$!
wait "$a6"; r6=$?
wait "$a8"; r8=$?
wait "$ref"; rb=$?
printf 'exit_codes %s %s %s\n' "$r6" "$r8" "$rb"
if ((r6 || r8 || rb)); then exit 1; fi
python3 audit_activation_bits.py
