# 12月4日全量验证结果

后续两组全量已完成：新低预算62.976/67.8，匹配A4作者损失高预算62.032/69.9；[最新配对分析和下一组控制](12-dec04-low-budget-loss.md)。

Qwen2.5-VL-3B的图文分别取均值损失＋A4模态分组校准，完成TextVQA 5000题和OCRBench 1000题。

| 任务 | 同预算历史A4 | 本轮A4 | 差值 | 配对95%区间（点） |
|---|---:|---:|---:|---|
| TextVQA 5000题 | 61.652 | **63.912** | **+2.260** | **[1.057, 3.465]** |
| OCRBench 1000题 | 67.8 | **68.4** | +0.6 | [-1.892, 3.103] |
| 新DocVQA 256页，高预算主对照 | 77.233 | **79.573** | +2.340 | [-2.035, 6.682] |
| 新DocVQA 256页，低预算次对照 | 71.239 | **76.846** | **+5.608** | **[0.916, 10.350]** |

TextVQA全量有明确正向差异；OCRBench和新DocVQA高预算主对照的区间仍跨零。新DocVQA四组全部完成，低预算次对照显示正向差异；追加两项预算比较的Bonferroni97.5%区间为[0.227,11.049]，也位于零上方。主次对照角色保持原登记。

## 这次比较了什么

两边推理均为W4A4、模态排序group64、252个解码器线性投影，216个投影有CMC；BF16补偿因子均为1,027,104,768字节，每个token为13104个激活量化组。图像编码器、输出头和注意力计算保留浮点路径。

历史对照使用A8校准得到的平滑参数，本轮采用A4分组校准并更换损失。因此这个提升属于整套校准变化，不能只归因于损失函数。新旧5000题的题号、图像身份和实际提示token逐题相同；新候选128题与全量中的对应题，答案、分数和四项实际输入张量全部一致。

排除开发集128张图片涉及的全部206道题后，剩4794题：本轮63.7964、历史61.6083，差+2.1882，按图像配对95%区间[0.9685,3.4365]。这是排除开发图片的敏感性分析。

## 生成表现

5000题平均生成token从8.0246降至6.5226；触及128个token上限的题，从126道降至77道。生成上限没有调整。这是描述性结果，不直接证明分数变化来自哪一项机制。

## OCR补跑

最初OCR显存上限设为20000 MiB，8道大图出现OOM。原始1000题预测、8条失败记录和日志完整保留。补跑时仅把上限调到22500 MiB，在独占空卡上重做这8题；实际四项输入张量逐题与原记录一致。其余992道成功答案直接复用，再用相同官方任务重算1000题得分，得到684/1000。最终没有漏题或按失败零分代替补跑。

## 独立文档确认

256页来自243份源文档，此前两轮的469份源文档均已排除。相同高CMC预算下，新方法ANLS79.5730、历史77.2328；按源文档配对差+2.3402，95%区间[-2.0352,6.6815]，胜40、负37、平179。四项实际输入张量完全一致。

低CMC版本的新旧ANLS为76.8465/71.2386，差+5.6079，按源文档95%区间[0.9155,10.3501]。两者补偿存储均为262,545,408字节。高预算与低预算分别比较，没有把跨预算差值当作同预算收益。

[完整四组与配对记录](../records/results/server-author/20261204并行对照/文档确认完成与低预算准备/masquant-normalized-docvqa-20261204/docvqa-paired.json) · [两项比较的追加校正区间](../records/results/server-author/20261204并行对照/文档确认完成与低预算准备/masquant-normalized-docvqa-20261204/docvqa-family2-intervals.json)

## 正在补的消融

已启动另一套TextVQA5000＋OCRBench1000：保持A4校准、模态排序、128条、2轮、seed2、lr0.05和CMC预算一致，改回作者原损失。它与本轮新损失直接对照，回答损失设置到底贡献多少。该消融在看到新候选全量TextVQA后登记，先前128题开发结果已知，属于解释性验证。

这一轮完成了一个可测的W4A4改进，但还没有达到最强对照水平。已有SplitQ隔离支路也降为4位的结果为73.542/74.9，比本轮高9.630/6.5点；校准条数、轮数、结构和参数预算也不同。后续方法仍需提高效果和效率。

## 低补偿预算全量验证已排队

沿用同一新校准检查点，把CMC ratio固定为0.05，独立完成TextVQA5000＋OCRBench1000。旧低预算基准为59.852/63.9，128题开发集中新版本64.7656略低于旧65.7813；本次是验证新文档收益的跨任务表现，不是已有TextVQA胜出的候选扩展。两项全量结果无论正负均保留，报告95%和两项比较校正97.5%区间。当前作者损失消融全部派发后，空卡自动接续。

[低预算登记与脚本哈希](../records/results/server-author/20261204并行对照/文档确认完成与低预算准备/masquant-normalized-modal-low-full-20261204/registered.json)

![新文档同预算对照](../records/results/server-author/20261204并行对照/图表/docvqa_two_budgets_20261204.png)

## 记录入口

- [全量总分与12分块校验](../records/results/server-author/20261204并行对照/全量验证完成/masquant-normalized-modal-full-20261204/full-results.json)
- [全量配对区间、排除开发图片分析](../records/results/server-author/20261204并行对照/全量验证完成/masquant-normalized-modal-full-20261204/full-paired.json)
- [原始8题失败](../records/results/server-author/20261204并行对照/全量验证完成/masquant-normalized-modal-full-20261204/attempts/ocrbench.try001/results/failures.jsonl)
- [8题补跑与992题复用记录](../records/results/server-author/20261204并行对照/全量验证完成/masquant-normalized-modal-full-20261204/attempts/ocrbench.memory-recovery001/results/done.json)
- [新文档主对照](../records/results/server-author/20261204并行对照/全量验证完成/masquant-normalized-docvqa-20261204/docvqa-primary-high-paired.json)
- [作者损失消融登记](../records/results/server-author/20261204并行对照/全量验证完成/masquant-author-loss-modal-full-20261204/registered.json)
- [270个冻结来源文件的下载校验](../records/results/server-author/20261204并行对照/全量验证完成/archive-download-verification.json)

![全量与新文档配对差异](../records/results/server-author/20261204并行对照/图表/normalized_full_paired_20261204.png)
