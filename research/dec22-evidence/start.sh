#!/usr/bin/env bash
# Run inside the evidence22 directory beside the original parent evaluation artifacts.
set -eu
cd "$(dirname "$0")"
test ! -f STOP || { echo 'STOP is present. No new jobs submitted.';exit 1; }
py=/homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python
sp=/homeB/wujiaheng/masquant-splitq-stage-20261202/.eval-venv/bin/python
test -x "$py" && test -x "$sp"
test -f ../universal21.json && test -f ../only18-inputs/draw1-seed2-author/registered.json
test -f ../only18-inputs/draw2-seed2-author/registered.json
export HF_HUB_OFFLINE=1
for file in prepare real_prepare small_prepare;do
 case "$file" in prepare) d=cache;; real_prepare) d=real;; small_prepare) d=small;; esac
 test -s "$d/dev.json" || CUDA_VISIBLE_DEVICES='' "$py" "$file.py" >"$file.log" 2>&1
done
grep -qs 'strict weight checks passed' chk-mas.log || CUDA_VISIBLE_DEVICES='' "$py" layer_check.py mas >chk-mas.log 2>&1
grep -qs 'strict weight checks passed' chk-sp.log || CUDA_VISIBLE_DEVICES='' "$sp" layer_check.py split >chk-sp.log 2>&1
launch(){
 local logfile=$1;shift
 nohup python3 -u "$@" >>"$logfile" 2>&1 </dev/null &
 echo "$! $*"
}
for g in 0 1 3;do
 launch "worker$g.log" dispatch.py "$g"
 launch "realworker$g.log" real_queue.py "$g"
 launch "smallworker$g.log" small_queue.py "$g"
done
launch monitor.log monitor.py --watch
launch challenge.log challenge.py

launch audit_answers.log audit_answers.py --watch
