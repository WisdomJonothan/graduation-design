#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 6>>errorqueue21.lock
flock -n 6 || exit 0
for task in doc ocr;do
 entry=doc18gate
 if [[ $task == ocr ]];then entry=ocr18fullgate;fi
 for g in draw1-seed2 draw2-seed2;do
  for a in base rank both;do
   until test -s "$task$a-$g-author/diagnostic-summary.json";do sleep 60;done
  done
  bash "$entry.sh" "${task}gate" "$g" author
 done
done
