set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
python="$root/.venv-fa312/bin/python"
export CUDA_VISIBLE_DEVICES=2 inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd author/masquant
work="$root/results/w4a4-work"
scales=$(find "$work/training" -name mas_parameters.pth -print -quit)
for variant in a4-layer1-oproj-a6 a4-layer1-oproj-a8; do
DIAG_VARIANT="$variant" "$python" "$root/diagnose_a4_bitprobe.py" \
 --model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer \
 --wbits 4 --abits 4 --quantize --LR --rank 0.2 --quant_cmc 0 --seed 2 \
 --scales_path "$scales" --save_low_rank_adapters "$work/cmc-rank02.pt" \
 --output_dir "$root/results/w4a4-causal-probes/inference"
done
echo "Causal probes completed"
