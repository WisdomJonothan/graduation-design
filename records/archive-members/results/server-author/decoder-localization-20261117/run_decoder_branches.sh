set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
export CUDA_VISIBLE_DEVICES=1 inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd author/masquant
"$root/.venv-fa312/bin/python" "$root/diagnose_decoder_branches.py" --variant native-fa2 --limit 16
"$root/.venv-fa312/bin/python" "$root/diagnose_decoder_branches.py" --variant native-sdpa --limit 16
scales=$(find "$root/results/w4a8-work/training" -name mas_parameters.pth -print -quit)
"$root/.venv-fa312/bin/python" "$root/diagnose_decoder_branches.py" --variant a8cal-a4 --limit 16 \
 --model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 4 --quantize --LR --rank 0.2 --quant_cmc 0 --seed 2 \
 --scales_path "$scales" --save_low_rank_adapters "$root/results/w4a8-work/cmc-rank02.pt" --output_dir "$root/results/decoder-branch-probe/inference"
