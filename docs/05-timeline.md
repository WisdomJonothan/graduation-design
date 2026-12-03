# 实验时间线与过程记录

日期来自已有文件/归档标签，不把归档日期当成每条实验实际启动时刻。精确起止见各自run、done和日志。

| 阶段 | 做了什么 | 原始位置 |
|---|---|---|
| 初始准备 | 量化范围、FP16问答、正式OCRBench与TextVQA流程、服务器环境 | [本地说明与入口](../scripts/local)；[早期服务器结果](../records/results/server-author) |
| 11月中旬 | W4A8/A6、NaN、重复/乱码、Q/K/V/O定位、梯度和分层扫描 | [历史日志/压缩归档](../records/archive-members/results/server-author) |
| 11月30日—12月1日 | EOS/长度/固定前缀、A4分组排序、损失配对、ScienceQA | [各轮本地输出](../records/local-output)；[12月1日归档](../records/results/server-author/20261201归档) |
| 12月2日 | 同预算CMC拟合、打乱、谱秩、SplitQ、独立DocVQA | [固定预算实验](../records/results/server-author/20261202固定预算实验) |
| 12月3日 | 全量秩对照收尾、7B128、RTN、SplitQ隔离4位全量 | [最新阶段](../records/results/server-author/20261203阶段结果) |
| 12月3日 | 真正连续A4分组校准、自己的白化/CMC与128题排序对照 | [校准](../records/results/server-author/20261203阶段结果/真正分组A4校准)；[排序](../records/results/server-author/20261203阶段结果/真正A4校准模态排序) |
| 12月3日 | 训练推理差异、实际残差拟合、反馈六投影与完整128题 | [局部候选](../records/results/server-author/20261203阶段结果/输出反馈候选)；[问答](../records/results/server-author/20261203阶段结果/输出反馈128) |

早期研究计划和导师汇报保留在[reports](../reports)。计划中的任务不代表已完成。旧进度摘要是当时快照，最新结论见README及结果总表。

第一次反馈预检曾误绑定fit-population清单；已改回历史128题实际使用的fit清单，失败日志与当时脚本位于该实验的preflight-attempt001。没有删除失败证据。
