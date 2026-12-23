set -eu
exec 8>>watch17.lock
flock -n 8 || exit 0
for i in {1..480};do
 python3 audit_live17.py
 if [ "$(find . -mindepth 2 -maxdepth 2 -name diagnostic-summary.json |grep -Ec '^./(scale17b|prev17|repeat17)-')" -eq 14 ];then break;fi
 sleep 90
done
