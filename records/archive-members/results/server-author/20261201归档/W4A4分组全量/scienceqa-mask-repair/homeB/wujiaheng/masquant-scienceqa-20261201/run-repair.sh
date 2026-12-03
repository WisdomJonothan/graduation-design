set -euo pipefail
cd "/homeC/wujiaheng/masquant-repro"
p="/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python"
q="/homeB/wujiaheng/masquant-scienceqa-20261201"
"$p" "$q/repair_scienceqa_mask.py" dense-probe --output "$q/dense-probes" > "$q/dense-probes.log" 2>&1
"$p" "$q/repair_scienceqa_mask.py" strict-probe --output "$q/strict-probes" > "$q/strict-probes.log" 2>&1
"$p" "$q/repair_scienceqa_mask.py" strict-full --output "/homeB/wujiaheng/masquant-full-w4a4-20261201/strict-science4241-maskfixed" > "$q/strict-full.log" 2>&1
