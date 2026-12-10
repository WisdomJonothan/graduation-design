#!/usr/bin/env python3
"""Build a stage that blends only a regex-selected subset of text smooth scales
toward another arm (surgical blend)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import torch


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SKIP = {"attempts", "smoke-done.json", "training-registered.json", "factorial-cmc-done.json",
        "cmc-location.json", "cmc-build.log", "full-launcher.log", "smoke-launcher.log",
        "resource-status.json"}


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name in SKIP:
            continue
        if p.is_file():
            shutil.copy2(p, dst / p.name)
        elif p.is_dir() and p.name in {"sources", "runtime", "attempts"}:
            shutil.copytree(p, dst / p.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--only", required=True, help="regex matched against param name")
    args = ap.parse_args()

    donor, src, other, dst = (Path(p) for p in (args.donor, args.src, args.other, args.dst))
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(donor, dst)
    att = next((dst / "attempts").glob("full-*"))
    ck_src = next((src / "attempts").glob("full-*/training/*/mas_parameters.pth"))
    ck_other = next((other / "attempts").glob("full-*/training/*/mas_parameters.pth"))
    ck_dst = next(att.glob("training/*/mas_parameters.pth"))

    A = torch.load(ck_src, map_location="cpu", weights_only=False)
    B = torch.load(ck_other, map_location="cpu", weights_only=False)
    pat = re.compile(args.only)
    out, mixed, total = {}, 0, 0
    for layer in A:
        sa, sb = A[layer], B[layer]
        new = type(sa)()
        for name, tensor in sa.items():
            total += 1
            if name.endswith("_smooth_scale") and pat.search(name) and name in sb:
                a = tensor.float()
                b = sb[name].float()
                v = (1 - args.alpha) * a + args.alpha * b
                tiny = v.abs() < 1e-6 * a.abs().max()
                if bool(tiny.any()):
                    v = torch.where(tiny, a, v)
                new[name] = v.to(tensor.dtype).contiguous()
                mixed += 1
            else:
                new[name] = tensor
        out[layer] = new
    torch.save(out, ck_dst)
    sha = digest(ck_dst)

    for rec_path in [dst / "full-done.json", att / "observations.json"]:
        rec = json.loads(rec_path.read_text())
        rec["checkpoint"] = str(ck_dst)
        rec["checkpoint_sha256"] = sha
        rec["attempt"] = str(att)
        rec_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")

    common = dst / "factorial_common.py"
    text = common.read_text()
    if dst.name not in text:
        text += ("\n\nPROFILES[%r] = {'activation_bits': 4, 'order': 'modal', 'loss': 'modal_mean',\n"
                 "                   'loss_text': '0.5*(Et/dt+Ev/dv), native BF16 reductions',\n"
                 "                   'artifact_volume': 'homeC'}\n" % dst.name)
        common.write_text(text)

    print(json.dumps({"stage": str(dst), "sha": sha, "mixed": mixed, "total": total,
                      "attempt": str(att)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
