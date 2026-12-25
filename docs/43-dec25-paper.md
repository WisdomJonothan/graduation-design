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
| 候选扩展到 top-3（起始，探索性） | 63.76 | -1.04 | 203 | 15 / 25 |
| 候选扩展到 top-4（起始，探索性） | 63.76 | -1.04 | 207 | 15 / 25 |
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

分片级补充：gateon-0 为 67.96（gate-0 为 65.58，基线 64.8）；gateon-1 为 66.19（gate-1 为 64.69，基线 66.37）。后者组合仍低于基线 0.18，不能只报相对 Gate 的增益。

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

- gateon-1（RangeGate+OnsetGuard，input-1 分片，499 题）已完成：基线 66.37、Gate 单独 64.69、二者组合 66.19（对 Gate +1.50；47 次交换，13 更好 / 4 更差，非改选题 0 变化），仍低于基线 0.18。两个跑过组合的分片上，门控相对 Gate 分别 +2.38 和 +1.50（单分片，噪声大）。
- lvk3-0 / lvk4-0（OnsetGuard 候选集大小 k=3/4，input-0 分片）已完成：均为 63.76（-1.04），203/207 次交换，15 更好 / 25 更差，已作为探索性两行补入论文表 3。
- 论文 PDF 已编译为 `paper/main.pdf`（9 页）；gateon-1 与 top-k 结果已补入论文 6.3 与表 3（top-k 两行标注探索性）。

## 12 月 25 日晚：转向机制层面的两个新方向（回应“要机制、不要工程拼凑”）

- 用户定调（m01288）：论文要的是真正能提升、有泛化性的机制，不是工程性办法，也不是凭空设定的比例和数字。
- 方向 A（AOP，答案起点精度）：假设 W4A4 的伤害集中在 answer-onset token 的决策上，只对该位置的 token 用更高激活精度（权重仍 W4）应能收回大部分 BF16 差距，且中段 token 对照应无效。脚本 `research/dec25-guard/aop.py`，19:00 启动 aop16-0（起始 token 16 位）、aop8-0（起始 token 8 位）、aop16all-0（全部 prompt token 16 位）三个配置，均在 shard-0（input-0，base 64.8）。
- 方向 B（onset 加权校准 CMC）：在 CMC 重建损失中对 onset token 加权（λ 16），检验“校准误差聚焦决策位置”是否带来增益；训练与评估计划在 `/homeB/wujiaheng/masquant-onsetcalib-a4-20261225-l16`，先等 CMC 构建完成。
- 机理先验（shard-0 500 题）：base 64.8、guard 65.4；43 次交换中 base 独对 9、alt 独对 11、同对 23；仅对交换集合取 oracle 上限 66.84（+2.04）；全量 4995 题 margin 中位数 1.38，margin≤1 占 40.4%，510 次交换 113 好 68 差（62% 精度）。
- AOP 结果（19:20，均 shard-0，n=500，base 64.80）：起始 token 8 位 66.22（+1.42，better 43/worse 34）；起始 token 16 位 64.28（−0.52，39/44）；全部 prompt token 16 位 67.84（+3.04，56/42）。解读：只给起始 token 更高精度没有稳定收益（8 与 16 位符号相反，单分片噪声内）；把全部 prompt 激活升到 16 位只收回 BF16 差距（12.99 分）的约 23%，说明 W4A4 的损伤分布在 prompt 各 token，起点是损伤显现和可局部修复的位置，不是损伤产生的唯一位置。方向 A 作为“起点精度分配”story 不成立。
- 待收：onset 加权校准的 CMC 构建（pid 2977442）在 19:20 进行到第 23 层 low-rank decomposition，完成后 register arm `onset` 并在 input-0 评估，对照 base 64.8。

## 12 月 25 日 19:54：两条机制假设的最终结果与收缩结论

- onset 加权校准（λ=16，仅对答案起始位置 token 的重建损失加权；同 128 张图、同优化器、同评估协议，唯一变化是该权重）已评估三片：
  - 分片 0：63.28 对基线 64.80（−1.52，58 好后 73 差）
  - 分片 1：64.79 对 66.37（−1.58，59 好后 66 差）
  - 分片 2：66.72 对 65.04（+1.68，61 好后 51 差）
  - 三片平均 −0.47。没有证据支持该假设；与 AOP 一样，不能写成方法卖点。
- 关于 bind：onset arm 第一次评估因 eval_budget 的哈希一致性断言（fit/widths.json 的 scale_sha256、mapping metadata 的 scale_sha256 与传入 scales 必须一致）失败；按 mean arm 的固定顺序绑定协议重新生成 `masquant-onset-full-20261225`（未重拟合任何通道顺序，仅把新 checkpoint 的 sha 与 cmc 路径写入 metadata / widths.json）后通过；rank.py 末尾的 diagnostic-summary 段在 eval_budget 改变工作目录后用了相对路径，三个 eval 的逐题分数都已落盘，只是汇总文件需由 `score_onsetg.py` 单独写。
- 收缩：综合 12 月 25 日全部证据——OnsetGuard（拟合 5 系数 + 末层分差 ≤1 门限）全量 +0.79/OCRBench +0.8、六组校准抽样 6/6 正、但依赖拟合系数与门限；RangeGate 依赖经验候选比例网格和 0.9 误差门限；AOP 起点高精度无稳定收益；onset 加权校准三片平均 −0.47——当前没有达到“机制层面、可泛化、无凭空阈值/比例”的论文标准。论文草稿 `paper/main.pdf` 只能作为阶段记录，不作为可投稿版本。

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
