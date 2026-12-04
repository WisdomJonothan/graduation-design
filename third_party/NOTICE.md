# 第三方工作与材料

本仓库是研究记录和实验整理。作者方法来源为Alibaba EfficientAI的MASQuant，固定commit 3d32ae427eec57166ea67f3018cd4568be84496f，上游Apache-2.0许可副本随附。上游原始代码中的版权和许可继续有效；本仓库的修改、过程记录和实验结果与上游原始实现区分。

Qwen2.5-VL模型、SplitQ实现、lmms-eval评测器以及TextVQA、OCRBench、DocVQA和ScienceQA数据遵循各自上游许可。这里不重新许可这些材料，不提供原始模型权重和完整评测图片/表格。

结果样本包含评测所需的题号、问题、参考答案、模型输出和逐题分数，其用途为核查实验。原始数据来源与revision见各轮配置。历史脚本和归档保留其来源标签，不把上游贡献声明为本项目原创。

历史对照中也保留RPTQ4LLM和SplitQ的部分实现，原MIT许可分别见records/local-output/dec01-study/RPTQ4LLM/LICENSE和records/local-output/dec01-study/SplitQ/LICENSE。

本次静态代码比较另外保留thu-nics/MBQ的七份固定源码/配置文件，commit a4d460dfb4b1c07b5d1f3ddda6e86d1c90d6e7f1；原MIT许可见MBQ-LICENSE及记录目录的LICENSE。上游贡献保持其归属，静态审查不等于本项目已复现MBQ。
