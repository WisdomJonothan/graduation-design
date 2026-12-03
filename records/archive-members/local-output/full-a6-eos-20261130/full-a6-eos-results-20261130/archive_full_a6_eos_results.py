import hashlib
import tarfile
from pathlib import Path

root=Path(".")
paths=[]
for bias in (0,2):
    for part in (0,1):
        paths.append(Path(f"results/full-a6-eos-{bias}-part{part}-20261130"))
paths += [
    Path("results/full-a6-eos-oom787-retry-20261130"),
    Path("results/full-a6-eos-audit-20261130.json"),
    Path("results/full-a6-eos-final-audit-20261130.json"),
    Path("results/full-a6-eos-plan-20261130.json"),
    Path("results/full-a6-eos-final-completed-20261130.txt"),
]
paths += list(Path("results").glob("full-a6-eos-*-20261130.log"))
paths.append(Path("results/full-a6-oom787-retry.log"))
paths += [Path(name) for name in [
    "eval_full_a6_eos.py","run_full_a6_eos.sh","run_full_a6_eos_all.sh",
    "audit_full_a6_eos.py","audit_full_a6_eos_final.py",
    "retry_full_a6_787.py","retry_full_a6_787.sh","archive_full_a6_eos_results.py",
]]
assert Path("results/full-a6-eos-final-completed-20261130.txt").exists()
out=Path("full-a6-eos-results-20261130.tar.gz")
with tarfile.open(out,"w:gz") as archive:
    for path in paths:
        assert path.exists(),path
        archive.add(path)
print(out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
