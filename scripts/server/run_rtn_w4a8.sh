set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
python="$root/.venv-fa312/bin/python"
work="$root/results/rtn-w4a8-work"
test -s "$root/results/author-w4a6-cmc-full/summary.json"
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 HF_HOME="$root/.hf"
export inference_mode=split_scales EXPERIMENT_LABEL=rtn-w4a8
mkdir -p "$work"
scales=$(find "$root/results/w4a8-work/training" -name mas_parameters.pth -type f -print -quit)
test -s "$scales"
"$python" - "$scales" "$work/identity-scales.pt" <<'PY'
import sys

import torch

trained = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
assert set(trained) == set(range(36))
identity = {
    layer: {key: torch.ones_like(scale) for key, scale in values.items() if key.endswith("_smooth_scale")}
    for layer, values in trained.items()
}
torch.save(identity, sys.argv[2])
print("Calibrated values discarded. Using identity scales in all 36 layers.")
PY
cd "$root/author/masquant"
exec "$python" "$root/run_quant_control.py" --model "$root/models/Qwen2.5-VL-3B-Instruct" \
    --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 8 --quantize --rank 0 \
    --scales_path "$work/identity-scales.pt" --output_dir "$work/inference"

