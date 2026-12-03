set -uo pipefail
cd "$HOME/masquant-repro"
REPRO_GPU=0 DECODE_CACHE=1 MODEL_GROUP=a6 EOS_BIAS=0 bash run_eos_length128.sh >results/eos-length128-a6-0-20261130.log 2>&1 &
p0=$!
REPRO_GPU=1 DECODE_CACHE=1 MODEL_GROUP=a6 EOS_BIAS=2 bash run_eos_length128.sh >results/eos-length128-a6-2-20261130.log 2>&1 &
p1=$!
wait "$p0"; r0=$?
wait "$p1"; r1=$?
printf 'exit_codes %s %s\n' "$r0" "$r1"
if ((r0 || r1)); then exit 1; fi
python3 audit_eos_length128.py
