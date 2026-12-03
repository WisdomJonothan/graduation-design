"""Verify the published archive against its file manifest."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
records = json.loads((root/'manifests/files.json').read_text(encoding='utf8'))
bad = []
for row in records:
    p = root/row['repository_path']
    if not p.is_file() or p.stat().st_size != row['repository_bytes'] or hashlib.sha256(p.read_bytes()).hexdigest() != row['repository_sha256']:
        bad.append(row['repository_path'])
print(json.dumps({'manifest_records':len(records),'mismatches':bad},ensure_ascii=False,indent=2))
sys.exit(bool(bad))
