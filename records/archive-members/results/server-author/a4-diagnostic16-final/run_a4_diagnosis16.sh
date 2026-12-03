set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
python="$root/.venv-fa312/bin/python"
export CUDA_VISIBLE_DEVICES=2 inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd author/masquant
if [ ! -f "$root/results/w4a4-diagnosis16/reference-15.pt" ]; then
DIAG_VARIANT=bf16 "$python" "$root/diagnose_a4_layers16.py"
fi
DIAG_VARIANT=bf16-sdpa "$python" "$root/diagnose_a4_layers16.py"
for bits in 8 6 4; do
    work="$root/results/w4a${bits}-work"
    scales=$(find "$work/training" -name mas_parameters.pth -print -quit)
    DIAG_VARIANT="w4a$bits" "$python" "$root/diagnose_a4_layers16.py" \
      --model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer \
      --wbits 4 --abits "$bits" --quantize --LR --rank 0.2 --quant_cmc 0 --seed 2 \
      --scales_path "$scales" --save_low_rank_adapters "$work/cmc-rank02.pt" \
      --output_dir "$root/results/w4a4-diagnosis16/inference"
done
echo "Layer diagnosis completed"
