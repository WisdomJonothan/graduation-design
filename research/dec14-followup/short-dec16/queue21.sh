#!/bin/bash
set -u
cd "$(dirname "$0")"
for task in doc ocr;do
 entry=doc18
 if [[ $task == ocr ]];then entry=ocr18full;fi
 for group in draw1-seed2 draw2-seed2;do
 for arm in base rank both scale;do
 id=$task$arm-$group-author
 (
 flock -n 7 || exit 0
 if [[ -e "$id/diagnostic-summary.json" || -e "$id-21.started" ]];then exit 0;fi
 date >"$id-21.started"
 bash "$entry.sh" "$task$arm" "$group" author >"$id-21.log" 2>&1
 echo "$id exit=$? $(date)"
 ) 7>>"$id-21.lock"
 done
 done
done
