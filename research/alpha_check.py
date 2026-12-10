import sys, torch

paths = {
    "lm": "/homeB/wujiaheng/masquant-normalized-modal64-a4-20261204/attempts/full-20261204T060737175633Z/training/Qwen2.5-VL-3B-Instruct-2epochs-w4a4--1204-140742.861586-split_scales/mas_parameters.pth",
    "l0": "/homeB/wujiaheng/masquant-train-modal64-20261204/attempts/full-20261204T060422570780Z/training/Qwen2.5-VL-3B-Instruct-2epochs-w4a4--1204-140428.389363-split_scales/mas_parameters.pth",
}
import glob
cands = {
    "bt25": "/homeB/wujiaheng/masquant-bt25-20261209",
    "bt30": "/homeB/wujiaheng/masquant-bt30-20261210",
    "bt35": "/homeB/wujiaheng/masquant-bt35-20261209",
}
for name, stage in cands.items():
    g = glob.glob(stage + "/attempts/*/training/*/mas_parameters.pth")
    if g:
        paths[name] = g[0]
print(paths)

ck = {k: torch.load(v, map_location="cpu") for k, v in paths.items()}
lm, l0 = ck["lm"], ck["l0"]
for name in ("bt25", "bt30", "bt35"):
    if name not in ck:
        continue
    st = ck[name]
    d1 = d2 = 0.0
    for layer in lm:
        for k, t in lm[layer].items():
            if "text_smooth_scale" not in k:
                continue
            a = t.float().flatten()
            b = l0[layer][k].float().flatten()
            c = st[layer][k].float().flatten()
            d1 += float((c - a).sum())
            d2 += float((b - a).sum())
    print(name, "effective alpha vs Lm =", round(d1 / d2, 4))
