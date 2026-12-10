import hashlib, json, shutil, subprocess
from pathlib import Path
import torch

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--src", default="/homeB/wujiaheng/masquant-normalized-modal64-a4-20261204")
_ap.add_argument("--other", default="/homeB/wujiaheng/masquant-train-modal64-20261204")
_ap.add_argument("--donor", default="/homeB/wujiaheng/masquant-bmix-ld-20261209")
_ap.add_argument("--dst", required=True)
_ap.add_argument("--alpha-text", type=float, default=0.35)
_ap.add_argument("--alpha-vision", type=float, default=0.0)
_a = _ap.parse_args()
SRC = Path(_a.src); OTHER = Path(_a.other); BMIX = Path(_a.donor); DST = Path(_a.dst)
AT, AV = _a.alpha_text, _a.alpha_vision


def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def ckpt(stage):
    return Path(json.loads((stage / "full-done.json").read_text())["checkpoint"])


if DST.exists():
    shutil.rmtree(DST)
subprocess.run(["cp", "-a", str(BMIX), str(DST)], check=True)
for name in ("factorial-cmc-done.json", "cmc-location.json", "cmc-build.log"):
    p = DST / name
    if p.exists():
        p.unlink()

donor = json.loads((BMIX / "full-done.json").read_text())
donor_att = Path(donor["attempt"])
donor_ck = Path(donor["checkpoint"])
rel = donor_ck.relative_to(BMIX / "attempts" / donor_att.name)
att = DST / "attempts" / donor_att.name
out_ck = att / rel
out_ck.parent.mkdir(parents=True, exist_ok=True)

A = torch.load(ckpt(SRC), map_location="cpu", weights_only=False)
B = torch.load(ckpt(OTHER), map_location="cpu", weights_only=False)
mixed = snapped = 0
for L, dd in A.items():
    for n, t in dd.items():
        if "smooth_scale" in n and "all_in_one" not in n and n in B[L]:
            a = AT if "text" in n else (AV if "vision" in n else 0.0)
            out = (1.0 - a) * t + a * B[L][n].to(t.dtype)
            tiny = max(float(t.abs().max()), 1e-30) * 1e-6
            bad = out.abs() < tiny
            if bool(bad.any()):
                out = torch.where(bad, t, out)
                snapped += int(bad.sum())
            dd[n] = out
            mixed += 1
torch.save(A, out_ck)
digest = sha256(out_ck)

fd = json.loads((DST / "full-done.json").read_text())
fd["attempt"] = str(att)
fd["checkpoint"] = str(out_ck)
fd["checkpoint_sha256"] = digest
(DST / "full-done.json").write_text(json.dumps(fd, indent=1) + "\n")

obs = att / "observations.json"
o = json.loads(obs.read_text())
o["checkpoint"] = str(out_ck)
o["checkpoint_sha256"] = digest
obs.write_text(json.dumps(o, indent=1) + "\n")

fc = DST / "factorial_common.py"
t = fc.read_text()
if f"'{DST.name}':" not in t:
    anchor = f"'{BMIX.name}':"
    i = t.find(anchor)
    j = t.find("\n", i)
    row = (f" '{DST.name}':{{'activation_bits':4,'order':'modal',"
           f"'loss':'modal_mean','artifact_volume':'homeC'}},\n")
    fc.write_text(t[:j + 1] + row + t[j + 1:])

(DST / "BLEND.json").write_text(json.dumps({
    "src": str(SRC), "other": str(OTHER), "alpha_text": AT, "alpha_vision": AV,
    "mixed": mixed, "snapped": snapped, "checkpoint": str(out_ck),
    "checkpoint_sha256": digest}, indent=1) + "\n")
print(json.dumps({"dst": str(DST), "sha": digest, "mixed": mixed, "snapped": snapped,
                  "attempt": str(att)}, indent=1))
