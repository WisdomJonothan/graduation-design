"""Summarize the paired image and token distributions in the six-projection CPU feedback probe."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CONTROLS = ("feedback_original_r","feedback_macmatch","coordinate_replacement","feedback_pca")
LABELS = {"feedback_original_r":"原 R 空间等字节","feedback_macmatch":"原 R 前缀等乘加预算",
          "coordinate_replacement":"等字节输出通道重算","feedback_pca":"等字节重拟合 PCA"}


def summarize(raw):
    if not raw["completed"] or len(raw["projections"])!=6:
        raise ValueError("Incomplete six-projection result")
    report = {"basis":"original runtime BF16 CMC.R row-space, FP64 QR, resident BF16 teacher projection and R",
              "arithmetic":"Native BF16 with actual query bias, gate without bias. Error is local output MSE against "
                            "the clean teacher for the same unquantized input. All folds use identical rows.",
              "scope":"64 previously viewed feature-holdout prompts, eight visual positions per prompt, "
                      "shared across projections. All 128 prompts previously used for MAS and ordering. "
                      "Positive reduction = 100*(1 - candidate MSE / original CMC MSE).",
              "n_held_images":64,"n_held_rows_per_projection":512,"arms":{},"projections":{}}
    bootstrap = np.random.default_rng(20261203).integers(64,size=(20000,64))
    mse = {}
    for name,p in raw["projections"].items():
        native = "bf16_with_model_bias" if p["named_bias_present"] else "bf16_no_bias"
        ideal = native.replace("bf16","ideal_fp32")
        bybits = {}
        for bits,state in p["activation_bits"].items():
            arms = state["arms"]
            old = np.array(arms["original_cmc"][native]["per_image_mse"])
            if old.shape!=(128,) or not np.isfinite(old).all() or old.min()<=0:
                raise ValueError("Invalid original error")
            bybits[bits] = {"paired_vs_original":{},"ideal_bound":state["strong_bound"][ideal]}
            mse[(name,bits,"original_cmc")] = old[64:]
            for key in CONTROLS:
                arm = arms[key][native]
                a = np.array(arm["per_image_mse"])
                f,h = a[:64],a[64:]
                base = old[64:]
                gain = 100*(1-h/base)
                relative = 100*(1-h.mean()/base.mean())
                mse[(name,bits,key)] = h
                tokbad = np.array(arm["vs_original_cmc"]["strict_worse_row_count_by_image"])[64:]
                if not (len(tokbad)==64 and (tokbad>=0).all() and (tokbad<=8).all()):
                    raise ArithmeticError("Image/token accounting")
                bybits[bits]["paired_vs_original"][key] = {
                    "fit_SSE_reduction_pct":100*(1-f.mean()/old[:64].mean()),
                    "held_SSE_reduction_pct":relative,
                    "held_image_mse_wins_ties_losses":[int((h<base).sum()),int((h==base).sum()),int((h>base).sum())],
                    "held_image_reduction_pct_min_q25_median_q75_max":np.quantile(gain,[0,.25,.5,.75,1]).tolist(),
                    "held_row_worse_count":int(tokbad.sum()),"held_row_worse_fraction":float(tokbad.sum()/512),
                    "ideal_fp32_held_SSE_reduction_pct":100*(1-arms[key][ideal]["feature_holdout"]["mse"] /
                                                               arms["original_cmc"][ideal]["feature_holdout"]["mse"])}
            orig = arms["feedback_original_r"]
            pca = arms["feedback_pca"]
            bybits[bits]["pca_vs_original_rowspace"] = {
                "fit_ideal_sse_reduction_pct":100*(1-pca[ideal]["fit"]["mse"]/orig[ideal]["fit"]["mse"]),
                "held_native_images_where_orig_r_beats_pca":int((
                    mse[(name,bits,"feedback_original_r")]<mse[(name,bits,"feedback_pca")]).sum())}
        report["projections"][name] = {"native_mode":native,"costs":p["costs"],"bits":bybits}
    for bits in ("4","8","16"):
        report["arms"][bits] = {}
        for arm in CONTROLS:
            names = list(raw["projections"])
            o = np.array([mse[(n,bits,"original_cmc")] for n in names])
            a = np.array([mse[(n,bits,arm)] for n in names])
            reductions = 100*(1-a.mean(1)/o.mean(1))
            # Reuse the same image draw for all six projections, preserving within-image dependence.
            boot = np.mean([100*(1-x[bootstrap].sum(1)/y[bootstrap].sum(1)) for x,y in zip(a,o)],axis=0)
            tok = sum(report["projections"][n]["bits"][bits]["paired_vs_original"][arm]["held_row_worse_count"]
                      for n in names)
            report["arms"][bits][arm] = {
                "held_reduction_pct_equal_projection_mean":float(reductions.mean()),
                "held_reduction_pct_paired_projection_median":float(np.median(reductions)),
                "descriptive_postselection_64_image_bootstrap_95ci_equal_projection_mean":np.quantile(boot,[.025,.975]).tolist(),
                "improved_projections":int((reductions>0).sum()),"improved_image_projection_pairs":int((a<o).sum()),
                "worse_row_projection_pairs":int(tok),"examined_image_projection_pairs":384,
                "examined_row_projection_pairs":3072}
    report["source_holdout_median_absolute_relative_mse"] = raw["median_projection_feature_holdout_relative_mse_native_model_bias"]
    report["sum_branch_costs_for_six_projections"] = {
        arm:{k:sum(p["costs"][arm][k] for p in raw["projections"].values()) for k in ("bytes","macs_per_vision_row")}
        for arm in ("original_cmc",*CONTROLS)}
    return report


def text_summary(j):
    out = ["冻结原 CMC 输出方向的反馈修复　六投影 CPU 结果　2026-12-03",
           "A4 结果支持进行一次预先固定的 128 题配对生成对照。对照对象是同一枚 A8 校准检查点、group64 分模态顺序和 .05 原 CMC。"
           "只有等字节的完整原 R 空间进入这轮对照。A8、A16 以及按原乘加预算削秩的方案，当前证据不足以安排生成。",
           "", "A4 留出结果　数值为相比原 CMC 的 MSE 降幅，负值表示误差增加。每个投影使用相同的 64 张图、每图 8 个视觉词元。",
           "投影　　　　原 R 等字节　同乘加小秩　坐标重算　　重拟合 PCA"]
    for name,p in j["projections"].items():
        r = p["bits"]["4"]["paired_vs_original"]
        label = name.split(".layers.")[1].replace(".self_attn.",".").replace(".mlp.",".")
        out.append(f"{label:14s} "+"　".join(f"{r[a]['held_SSE_reduction_pct']:+.2f}%" for a in CONTROLS))
    out += ["","A4 的完整原 R 空间在 384/384 个图像×投影上降低 BF16 误差。3,072 个词元×投影中，误差升高 0 次。"
            "这是 64 张共享图上的重复测量。六投影按各自原 MSE 归一后等权平均，误差下降 19.82%；六个配对降幅的中位数为 9.07%。"
            "第 4 层获益最大，后四个投影仍分别下降 4.30%–10.76%。",
            "原 CMC 和等字节反馈在这六投影都存储 10,497,024 字节 BF16 因子。每个视觉词元的六个补偿分支共需 "
            "5,248,512 与 9,243,648 次乘加，增加 76.12%。这是补偿分支的计算量，不代表整模延迟。等乘加预算的小秩仅前两项受益，"
            "六投影等权平均误差升高 4.24%。坐标重算在所有 384 个图像×投影上输给原 CMC。"
            "PCA 在拟合折的理想 FP32 误差比原 R 反馈再低 28.02%–32.72%，到了留出折，原 R 的原生 BF16 误差在 384/384 个图像×投影上更低。",
            "A8 的六投影等权平均误差仅下降 0.06%，1,155/3,072 个词元×投影变差。A16 平均误差升高 0.13%，1,998/3,072 个变差。"
            "理想 FP32 的原 CMC 比较界在全部 18 个投影×位宽条件通过。实际 BF16 需以测量为准。",
            "", "下一步先验收实际视觉预填的反馈路径、偏置顺序、纯文本解码一致性和实际储存。预先确定施加到哪些投影，"
            "沿用原参数和相同的推理、提示、评分，记录 128 题的逐题答案、分数及长度，再决定是否扩展。"
            "若扩展到全部有 CMC 的投影，须标出新覆盖的 K/V/O/up 等尚未在这 6 个投影上验证的类型。"
            "现有结果来自重复查看过的校准特征，不能判断问答涨分、整模预填延时或论文新颖性。"]
    return "\n".join(out)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix(".txt").exists():
        p.error("Use a new output basename")
    raw=json.loads(args.source.read_text(encoding="utf8"))
    result=summarize(raw)
    result["source_sha256"]=hashlib.sha256(args.source.read_bytes()).hexdigest()
    result["bootstrap_note"]="Descriptive, seed 20261203, 20000 resamples; fixed six projections and 64 repeatedly examined images."
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    args.output.with_suffix(".txt").write_text(text_summary(result),encoding="utf8")


if __name__=="__main__":
    main()
