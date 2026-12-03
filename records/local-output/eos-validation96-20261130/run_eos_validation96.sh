set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
export CUDA_VISIBLE_DEVICES="${REPRO_GPU:?}" inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
scales=$(find "$root/results/w4a6-work/training" -name mas_parameters.pth -print -quit)
cd author/masquant
"$root/.venv-fa312/bin/python" "$root/eval_eos_validation96.py" --variant "${PROBE_VARIANT:-w4a4-all-noact-probe}" --limit 96 \
 --model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer \
 --wbits 4 --abits 6 --quantize --LR --rank 0.2 --quant_cmc 0 --seed 2 \
 --scales_path "$scales" --save_low_rank_adapters "$root/results/w4a6-work/cmc-rank02.pt" \
 --output_dir "$root/results/eos-validation96-${MODEL_GROUP}-${EOS_BIAS}-inference-20261130"
