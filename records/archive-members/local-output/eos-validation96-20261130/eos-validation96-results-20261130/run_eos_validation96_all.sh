set -uo pipefail
cd "$HOME/masquant-repro"
REPRO_GPU=0 DECODE_CACHE=1 MODEL_GROUP=a6 EOS_BIAS=0 bash run_eos_validation96.sh >results/eos-validation96-a6-0-20261130.log 2>&1 &
p0=$!
REPRO_GPU=1 DECODE_CACHE=1 MODEL_GROUP=a6 EOS_BIAS=2 bash run_eos_validation96.sh >results/eos-validation96-a6-2-20261130.log 2>&1 &
p1=$!
REPRO_GPU=2 DECODE_CACHE=1 MODEL_GROUP=bf16 PROBE_VARIANT=bf16 EOS_BIAS=0 bash run_eos_validation96.sh >results/eos-validation96-bf16-0-20261130.log 2>&1 &
p2=$!
REPRO_GPU=3 DECODE_CACHE=1 MODEL_GROUP=bf16 PROBE_VARIANT=bf16 EOS_BIAS=2 bash run_eos_validation96.sh >results/eos-validation96-bf16-2-20261130.log 2>&1 &
p3=$!
failed=0
for pid in "$p0" "$p1" "$p2" "$p3"; do
    wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
python3 audit_eos_validation96.py
