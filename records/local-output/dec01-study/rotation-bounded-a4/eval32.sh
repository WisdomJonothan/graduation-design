set -euo pipefail
w=/homeB/wujiaheng/masquant-rotation-bound7-calA4-20261201
out="$HOME/masquant-repro/results/w4a4-clip-20261201/rotate-calA4-bound7"
exec 9>"$w/eval32.lock"
if ! flock -n 9; then echo "Another worker owns the W4A4 bounded eval; skipping."; exit 0; fi
if [[ -s "$out/summary.json" ]]; then echo "Full 32-question evaluation already saved; skipping."; exit 0; fi
if [[ -e "$out/bf16_equivalence.json" ]]; then
 if ! /usr/bin/python3 -c 'import sys,json;sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "$out/bf16_equivalence.json"; then
  echo "Existing BF16 equivalence gate failed; see $out/bf16_equivalence.json" >&2
  exit 2
 fi
fi
if [[ -e "$out" ]]; then echo "Prior incomplete output preserved: $out" >&2; exit 3; fi
exec bash "$w/eval32.single.sh"
