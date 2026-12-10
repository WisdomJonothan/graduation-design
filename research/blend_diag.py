"""Diagnose why blending smooth scales across arms can collapse (near-zero cancellation)."""
import glob

import torch


def find(stage):
    ck = glob.glob(f"{stage}/attempts/full-*/training/*/mas_parameters.pth")
    assert ck, stage
    return torch.load(sorted(ck)[-1], map_location="cpu")


LM = find("/homeB/wujiaheng/masquant-normalized-modal64-a4-20261204")
L0 = find("/homeB/wujiaheng/masquant-train-modal64-20261204")


def mode_of(key):
    if ".text_smooth_scale" in key:
        return "text"
    if ".vision_smooth_scale" in key:
        return "vision"
    return "other"


total = {"text": 0, "vision": 0}
near_lm = {"text": 0, "vision": 0}
flips = {"text": 0, "vision": 0}
for layer in LM:
    for key, a in LM[layer].items():
        if not key.endswith("_smooth_scale"):
            continue
        m = mode_of(key)
        if m == "other":
            continue
        b = L0[layer][key]
        total[m] += a.numel()
        near_lm[m] += int((a.abs() < 1e-3).sum())
        flips[m] += int(((a * b) < 0).sum())

print("Lm near-zero (<1e-3):", near_lm, "of", total)
print("sign flips Lm vs L0:", flips, "of", total)

for alpha in (0.0, 0.25, 0.35, 0.5, 0.65, 1.0):
    near = {"text": 0, "vision": 0}
    tiny = {"text": 0, "vision": 0}
    for layer in LM:
        for key, a in LM[layer].items():
            if not key.endswith("_smooth_scale"):
                continue
            m = mode_of(key)
            if m == "other":
                continue
            b = L0[layer][key]
            v = (1 - alpha) * a + alpha * b
            near[m] += int((v.abs() < 1e-3 * v.abs().max()).sum())
            tiny[m] += int((v.abs() < 1e-6).sum())
    print(f"alpha={alpha}: near-zero(<1e-3*max) text={near['text']} vision={near['vision']}; tiny(<1e-6) text={tiny['text']} vision={tiny['vision']}")
