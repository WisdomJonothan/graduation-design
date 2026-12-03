set -euo pipefail
cd "$HOME/masquant-repro"
root="$PWD"
python="$root/.venv-fa312/bin/python"
export CUDA_VISIBLE_DEVICES=3 inference_mode=split_scales HF_HOME="$root/.hf" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd author/masquant
work="$root/results/w4a8-work"
scales=$(find "$work/training" -name mas_parameters.pth -print -quit)
common=(--model "$root/models/Qwen2.5-VL-3B-Instruct" --net qwen2.5-vl-3b --mode infer --wbits 4 --abits 4 --quantize --LR --rank 0.2 --quant_cmc 0 --seed 2 --scales_path "$scales" --save_low_rank_adapters "$work/cmc-rank02.pt" --output_dir "$root/results/w4a4-causal-probes/a8cal-inference")
DIAG_VARIANT=a4-with-a8-calibration "$python" "$root/diagnose_a4_causal.py" "${common[@]}"
"$python" "$root/eval_textvqa_a8cal_probe.py" --variant w4a4-a8cal-probe --limit 16 "${common[@]}"
