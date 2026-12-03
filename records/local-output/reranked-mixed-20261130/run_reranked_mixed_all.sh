set -euo pipefail
cd "$HOME/masquant-repro"
bash run_scan_on_a6.sh >results/a6-layer-scan-20261130.log 2>&1
python3 summarize_scan_on_a6.py
REPRO_GPU=0 DECODE_CACHE=1 ACT_PROBE=6 A4_BLOCKS=9 bash run_mixed_eos_reranked.sh >results/mixed-eos-reranked-9-20261130.log 2>&1
python3 audit_reranked_mixed.py
