set -uo pipefail
cd "$HOME/masquant-repro"
REPRO_GPU=0 DECODE_CACHE=1 MODEL_GROUP=a8 EOS_BIAS=0 DATA_PART=0 bash run_full_a8_eos.sh >results/full-a8-eos-0-part0-20261130.log 2>&1 &
p0=$!
REPRO_GPU=2 DECODE_CACHE=1 MODEL_GROUP=a8 EOS_BIAS=0 DATA_PART=1 bash run_full_a8_eos.sh >results/full-a8-eos-0-part1-20261130.log 2>&1 &
p1=$!
(
 set -e
 REPRO_GPU=3 DECODE_CACHE=1 MODEL_GROUP=a8 EOS_BIAS=2 DATA_PART=0 bash run_full_a8_eos.sh >results/full-a8-eos-2-part0-20261130.log 2>&1
 REPRO_GPU=3 DECODE_CACHE=1 MODEL_GROUP=a8 EOS_BIAS=2 DATA_PART=1 bash run_full_a8_eos.sh >results/full-a8-eos-2-part1-20261130.log 2>&1
) &
p2=$!
failed=0
for pid in "$p0" "$p1" "$p2"; do
 wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
python3 audit_full_a8_eos.py
