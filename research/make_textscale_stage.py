#!/usr/bin/env python3
"""Create a stage whose text-side smooth scales are the source arm's multiplied by a
constant factor (magnitude control for the text-blend experiment)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name in {"attempts", "smoke-done.json", "training-registered.json",
                      "factorial-cmc-done.json", "cmc-location.json", "cmc-build.log",
                      "full-launcher.log", "smoke-launcher.log", "resource-status.json"}:
            continue
        if p.is_file():
            shutil.copy2(p, dst / p.name)
        elif p.is_dir() and p.name in {"sources", "runtime"}:
            shutil.copytree(p, dst / p.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--factor", type=float, default=0.75)
    ap.add_argument("--profile", default=None)
    args = ap.parse_args()

    donor, src, dst = (Path(p) for p in (args.donor, args.src, args.dst))
    copy_tree(donor, dst)
    shutil.copytree(donor / "attempts", dst / "attempts")

    att = next((dst / "attempts").glob("full-*"))
    ckpt_src = next((src / "attempts").glob("full-*/training/*/mas_parameters.pth"))
    ckpt_dst = next(att.glob("training/*/mas_parameters.pth"))
    modules = torch.load(ckpt_src, map_location="cpu", weights_only=False)
    out, mixed = {}, 0
    for layer, sd in modules.items():
        new = type(sd)()
        for name, tensor in sd.items():
            if name.endswith("_smooth_scale") and ".text_" in name or ("text" in name and name.endswith("_smooth_scale")):
                new[name] = (tensor.to(torch.float32) * args.factor).to(tensor.dtype).contiguous()
                mixed += 1
            else:
                new[name] = tensor
        out[layer] = new
    torch.save(out, ckpt_dst)
    sha = digest(ckpt_dst)

    for rec_path in [dst / "full-done.json", att / "observations.json"]:
        rec = json.loads(rec_path.read_text())
        rec["checkpoint"] = str(ckpt_dst)
        rec["checkpoint_sha256"] = sha
        rec["attempt"] = str(att)
        rec_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")

    profile = args.profile or dst.name
    common = dst / "factorial_common.py"
    text = common.read_text()
    if profile not in text:
        text += (
            "\n\nPROFILES[%r] = {'activation_bits': 4, 'order': 'modal', 'loss': 'modal_mean',\n"
            "                   'loss_text': '0.5*(Et/dt+Ev/dv), native BF16 reductions',\n"
            "                   'artifact_volume': 'homeC'}\n" % profile
        )
        common.write_text(text)

    print(json.dumps({"stage": str(dst), "sha": sha, "mixed": mixed,
                      "attempt": str(att)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
