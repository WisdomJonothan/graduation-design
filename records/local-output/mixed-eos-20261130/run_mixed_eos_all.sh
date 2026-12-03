set -uo pipefail
cd "$HOME/masquant-repro"
REPRO_GPU=0 DECODE_CACHE=1 ACT_PROBE=6 A4_BLOCKS=0 bash run_mixed_eos.sh >results/mixed-eos-0-20261130.log 2>&1 &
a=$!
REPRO_GPU=1 DECODE_CACHE=1 ACT_PROBE=6 A4_BLOCKS=9 bash run_mixed_eos.sh >results/mixed-eos-9-20261130.log 2>&1 &
b=$!
wait "$a"; r0=$?
wait "$b"; r9=$?
printf 'exit_codes %s %s\n' "$r0" "$r9"
if ((r0 || r9)); then exit 1; fi
python3 audit_mixed_eos.py
