set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
export DECODE_CACHE=1 EOS_BIAS=0 CUDA_VISIBLE_DEVICES=3 inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
scales=$(find "$root/results/w4a4-work/training" -name mas_parameters.pth -print -quit)
cd author/masquant
for group in "$@"; do
export CLIP_GROUP="$group"
"$root/.venv-fa312/bin/python" "$root/a4_clip_study.py" \
 --model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer \
 --wbits 4 --abits 4 --quantize --LR --rank 0.2 --quant_cmc 0 --seed 2 \
 --scales_path "$scales" --save_low_rank_adapters "$root/results/w4a4-work/cmc-rank02.pt" \
 --output_dir "$root/results/w4a4-clip-20261201/inference-${CLIP_GROUP}" > "$root/results/w4a4-clip-20261201/$group.log" 2>&1
done
