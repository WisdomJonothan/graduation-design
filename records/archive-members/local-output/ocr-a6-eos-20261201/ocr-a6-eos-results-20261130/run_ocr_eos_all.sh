set -uo pipefail
cd "$HOME/masquant-repro"
pids=()
for gpu in 0 1 2 3; do
 bias=$((2*(gpu/2)))
 part=$((gpu%2))
 REPRO_GPU="$gpu" EOS_BIAS="$bias" DATA_PART="$part" bash run_ocr_eos.sh >"results/ocr-a6-eos-$bias-part$part-20261130.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
 wait "$pid" || failed=1
done
if ((failed)); then exit 1; fi
python3 audit_ocr_eos.py
