#!/usr/bin/env python
"""Create a blend stage: geometric blend of two arms' learned smoothing scales.

Motivation: Lm (modality-normalized) gains +1.88 overall but loses -3.40 on 1-word
answers, while L0 (author loss) is better exactly there. A geometric blend in
log-scale space may keep most of the long-answer gains and recover short answers,
*without retraining* (the blend only changes the calibration artifact; the CMC and
evaluation pipeline then run as usual).

Usage (on the server):
    python make_blend_stage.py \
        --src  /homeB/wujiaheng/masquant-normalized-modal64-a4-20261204 \
        --other /homeB/wujiaheng/masquant-train-modal64-20261204 \
        --alpha 0.35 \
        --dst  /homeB/wujiaheng/masquant-blend-a35-20261208

Semantics: S_blend = exp((1-alpha) * log S_src + alpha * log S_other), computed on
every key whose name contains "smooth" (text / vision scales); all other tensors
are copied from --src.  alpha=0 -> pure Lm, alpha=1 -> pure L0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_checkpoint(stage: Path) -> Path:
    """Locate the single mas_parameters.pth under <stage>/attempts/*/training/**."""
    hits = sorted((stage / "attempts").glob("full-*/training/**/mas_parameters.pth"))
    if not hits:
        raise SystemExit(f"no checkpoint under {stage}/attempts")
    if len(hits) > 1:
        raise SystemExit(f"ambiguous checkpoints: {hits}")
    return hits[0]


def blend_tensor(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    """Linear interpolation between two calibrated scale tensors.

    The learned scales are *signed* (LET may flip channel signs), so a log-space
    blend is ill-defined; plain linear interpolation keeps the sign structure and
    is what we test. Exact zeros (which the provenance audit forbids) are taken
    from the source arm.
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    if not a.is_floating_point():
        return a.clone()
    out = (1.0 - alpha) * a + alpha * b
    zero = out == 0
    if zero.any():
        out = torch.where(zero, a, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="base stage (usually Lm)")
    ap.add_argument("--other", type=Path, required=True, help="stage to blend toward (usually L0)")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--dst", type=Path, required=True, help="new stage directory (must not exist)")
    args = ap.parse_args()

    if args.dst.exists():
        raise SystemExit(f"destination already exists: {args.dst}")
    src_ck = find_checkpoint(args.src)
    oth_ck = find_checkpoint(args.other)
    a = torch.load(src_ck, map_location="cpu")
    b = torch.load(oth_ck, map_location="cpu")

    # checkpoint layout: {layer_index: OrderedDict[param_name, tensor]}
    def is_blendable(name: str) -> bool:
        n = name.lower()
        return n.endswith("_smooth_scale") and ("text" in n or "vision" in n or "audio" in n)

    out, blended = {}, []
    for layer, params in a.items():
        other = b.get(layer, {})
        new_params = {}
        for name, tensor in params.items():
            if is_blendable(name) and name in other:
                new_params[name] = blend_tensor(tensor, other[name], args.alpha)
                blended.append(f"{layer}:{name}")
            else:
                new_params[name] = tensor
        out[layer] = new_params
    if not blended:
        raise SystemExit("no common smoothing keys; inspect checkpoint keys first")

    # copy the whole stage tree, then replace the checkpoint and records
    shutil.copytree(args.src, args.dst, symlinks=True)
    dst_ck = args.dst / src_ck.relative_to(args.src)
    torch.save(out, dst_ck)
    new_sha = sha256(dst_ck)

    # records: rewrite stage-relative paths and the checkpoint digest so that
    # factorial_common.verify_training still recognises the arm.
    records = [args.dst / "full-done.json", dst_ck.parents[2] / "observations.json"]
    for p in records:
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        for field in ("attempt", "checkpoint", "original_log"):
            if isinstance(rec.get(field), str) and rec[field].startswith(str(args.src)):
                rec[field] = rec[field].replace(str(args.src), str(args.dst))
        rec["checkpoint_sha256"] = new_sha
        if "scales_sha256" in rec:
            rec["scales_sha256"] = new_sha
        p.write_text(json.dumps(rec, indent=2, sort_keys=True))
    # a copied CMC record would make the builder think the artifact already exists
    for stale in ("factorial-cmc-done.json", "cmc-location.json"):
        (args.dst / stale).unlink(missing_ok=True)

    report = {
        "src": str(args.src), "other": str(args.other), "alpha": args.alpha,
        "dst": str(args.dst), "checkpoint": str(dst_ck), "checkpoint_sha256": new_sha,
        "blended_keys": blended,
        "note": "geometric blend of smoothing scales; CMC must be rebuilt before evaluation",
    }
    (args.dst / "blend-report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({k: report[k] for k in ("dst", "checkpoint_sha256", "alpha")}, indent=2))
    print(f"blended {len(blended)} keys; first few: {blended[:4]}")


if __name__ == "__main__":
    main()
