# 12 月 25 日 | 答案选择门控与论文初稿

## 今天做了什么

在 12 月 24 日全量结果的基础上，形成明确论文 idea：**OnsetGuard**，一个训练无关（不更新权重、不增加前向）的 W4A4 解码门控。在回答起始位置，用 5 个中间层的 logit-lens 分差投票，结合末层 top-1/top-2 分差，判断量化模型是否选错，若是则交换 top-1 与 top-2。

做法：
1. 校准：两批各 128 张图，从量化模型首个生成位置抽末层 top-8 候选与 5 个中间层（0-based 23,27,31,33,34 → 1-based 24,28,32,34,35）的分差，拟合 5 系数加权逻辑回归（教师 = BF16 首词分布）。合并系数 c=(0.0577, 0.0099, 0.0231, -0.0013, 0.3543)。
2. 规则：末层分差 ≤ 1 且调整后分差 s<0 时，交换 top-2。
3. 脚本 `research/dec25-guard/`（lvgal.py / lvgal2.py / analyze.py / analyze2.py / gate.py / gateon.py / rank17-fit.json），服务器目录 `/homeB/wujiaheng/b0-recovery-1224/lvgal/`。

## 实验

### 分片消融（TextVQA 分片 0，500 题，基线 64.8，同一模型/量化）

| 变体 | 分数 | Δ | 交换数 | 更好/更差 |
|---|---:|---:|---:|---:|
| OnsetGuard（起始, 投票） | 65.4 | +0.60 | 43 | 11 / 9 |
| 前 3 个位置（投票） | 65.24 | +0.44 | 111 | 15 / 15 |
| 任意位置（投票） | 64.02 | -0.78 | 152 | 16 / 23 |
| 只看小分差、不投票（起始） | 62.88 | -1.92 | 207 | 39 / 48 |
| RangeGate 仅门控 | 65.58 | +0.78 | -- | 46 / 42 |
| RangeGate + OnsetGuard（独立运行） | 67.96 | +3.16 | 50 | 18 / 4（对门控） |

结论：起始位置与中间层投票两者都不可少。把规则放到后面的位置会被 EOS→内容 的交换拖累（152 次交换中 75 次是 EOS 被换掉）。只看分差盲换会崩。最后一行是单分片结果，SE≈2 分，不能当全量估计。

### 全量（12 月 24 日汇总，来自 docs/42）

| 方法 | TextVQA-5000 | OCRBench-1000 |
|---|---:|---:|
| B0 W4A4 | 63.912 | 68.4 |
| + OnsetGuard | 64.700 (+0.788) | 69.2 (+0.8) |
| + RangeGate | 64.220 (+0.308) | 71.0 (+2.6) |
| 两者 | 65.016 (+1.104) | 71.3 (+2.9) |

OnsetGuard 全量：113 题更好、68 题更差（符号检验 p≈5e-4，假设独立）；5000 题共交换 510 次。

### 六组校准抽样（固定 TextVQA 1000 题，两批 × 种子 2/3/4）

| 方法 | 均分 | 平均Δ | 提升组数 |
|---|---:|---:|---:|
| 基线 | 64.34 | -- | -- |
| 动态量化 | 64.82 | +0.48 | 5/6 |
| OnsetGuard | 65.38 | +1.04 | 6/6 |
| 动态量化 + OnsetGuard | 65.54 | +1.20 | 6/6 |
| RangeGate + OnsetGuard | 65.71 | +1.37 | 6/6 |

六组基线 61.40–66.98，单组波动大；逐组 Δ 与 CSV 见 `research/b0-replay/TextVQA-1000.csv`。该子集被多组复用，不是独立验证集。

### 进行中 / 待补

- gateon-1（RangeGate+OnsetGuard，input-1 分片，499 题）于 18:01 在 GPU0 启动。
- lvk3-0 / lvk4-0（OnsetGuard 候选集大小 k=3/4，input-0 分片）。
- 结果回来后补入消融表；若来不及，论文只报 k=2。
- 论文 PDF 已编译为 `paper/main.pdf`（9 页）；尚需在补完结果后重新编译并复核数字。

## 论文

文件在 `paper/`：`main.tex`、`refs.bib`、`make_fig.py`、`fig_results.pdf/png`、`main.pdf`（当前 9 页初稿）。
题目：*OnsetGuard: Training-Free Repair of Answer-Onset Decisions for W4A4 Quantized Multimodal LLMs*。
结构：摘要、引言、相关工作、设置、答案起始位置分析、方法（OnsetGuard + RangeGate）、实验（主表、六组抽样、消融、交换分析、成本）、局限、结论、两个附录。

## 局限（已写入论文第 7 节）

- 单模型（Qwen2.5-VL-3B-Instruct）、单量化配置（MASQuant，group64，CMC 0.20）、模拟 W4A4。
- 全量主结果是单种子（seed 2）；六组用同一子集复用，非独立验证集。
- 此前选方法时用过部分评测题，全量成绩含选择偏差。
- 没有 BF16 模型上跑门控的对照（无法区分是量化特异收益还是通用首词重排）；没有与 SplitQ 等强量化方法的同预算对比。
- 5 系数校准在 128×2 张图上拟合；换教师/提示/校准集可能改变系数。
- 未评 DocVQA；gateon-0 是单个噪声大的分片。

## 文件与链接

- 论文：[paper/main.pdf](../paper/main.pdf) · [paper/main.tex](../paper/main.tex)
- 方法代码：[research/dec25-guard](../research/dec25-guard)
- 六组复测：[research/b0-replay](../research/b0-replay)
- 全量汇总：[docs/42-full-results.md](42-full-results.md)
