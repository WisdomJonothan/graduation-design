set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Choose one available GPU}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then exit 2; fi
root="$HOME/masquant-repro"
cd "$root"
code="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run="${1:-$code/gpu-3b-check}"
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9 || exit 0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HOME="$root/.hf" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python="$root/.venv-fa312/bin/python"
for arm in reference candidate; do
    if [[ ! -f "$run/$arm/summary.json" ]]; then
        "$python" "$code/verify_loader.py" "$arm" --out "$run/$arm" > "$run/$arm.log" 2>&1
    fi
done
"$python" "$code/compare.py" "$run"
