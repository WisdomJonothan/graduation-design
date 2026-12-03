set -uo pipefail
cd "$HOME/masquant-repro"
REPRO_GPU=0 DECODE_CACHE=1 EOS_BIAS=0 bash run_eos_random128.sh > results/eos-random128-0-20261130.log 2>&1 &
control=$!
REPRO_GPU=1 DECODE_CACHE=1 EOS_BIAS=2 bash run_eos_random128.sh > results/eos-random128-2-20261130.log 2>&1 &
biased=$!
wait "$control"; rc0=$?
wait "$biased"; rc2=$?
printf 'exit_codes %s %s\n' "$rc0" "$rc2"
if ((rc0 || rc2)); then exit 1; fi
python3 audit_eos_random128.py
