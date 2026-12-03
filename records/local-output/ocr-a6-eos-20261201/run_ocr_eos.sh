set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
export CUDA_VISIBLE_DEVICES="${REPRO_GPU:?}" inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export EXPERIMENT_LABEL="ocr-a6-eos-${EOS_BIAS}-part${DATA_PART}-20261130"
scales=$(find "$root/results/w4a6-work/training" -name mas_parameters.pth -print -quit)
cd author/masquant
"$root/.venv-fa312/bin/python" "$root/run_ocr_eos.py" --model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 6 --quantize --LR --rank 0.2 --quant_cmc 0 --seed 2 --scales_path "$scales" --save_low_rank_adapters "$root/results/w4a6-work/cmc-rank02.pt" --output_dir "$root/results/ocr-a6-eos-${EOS_BIAS}-part${DATA_PART}-inference-20261130"
