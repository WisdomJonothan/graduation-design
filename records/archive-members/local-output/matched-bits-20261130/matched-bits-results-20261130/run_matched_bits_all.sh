set -uo pipefail
cd "$HOME/masquant-repro"
REPRO_GPU=0 DECODE_CACHE=1 ACT_PROBE=6 bash run_matched_bits.sh >results/matched-bits-6-20261130.log 2>&1 &
a6=$!
REPRO_GPU=1 DECODE_CACHE=1 ACT_PROBE=8 bash run_matched_bits.sh >results/matched-bits-8-20261130.log 2>&1 &
a8=$!
wait "$a6"; r6=$?
wait "$a8"; r8=$?
printf 'exit_codes %s %s\n' "$r6" "$r8"
if ((r6 || r8)); then exit 1; fi
python3 audit_matched_bits.py
