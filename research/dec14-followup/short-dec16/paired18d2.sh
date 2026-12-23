set -eu
for i in {1..720};do
 if python3 -c 'import json;from pathlib import Path;p=Path("cross18d2.json");assert p.exists() and sum(map(len,json.loads(p.read_text()).values()))==8' 2>/dev/null;then
 python3 paired18.py draw2-seed4 >paired18-d2.json
 exit 0
 fi
 sleep 60
done
exit 1
