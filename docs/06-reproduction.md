# 环境、复查与重建

## 环境

主服务器GPU为RTX3090 24GB。MAS环境Python3.12.16、PyTorch2.9.0+cu126、FlashAttention2.8.3，原服务器glibc2.31，FlashAttention曾因预编译wheel的glibc要求不匹配而在本机编译。原系统Python3.8和CUDA10.1编译器不代表研究环境。

SplitQ使用独立评测环境（PyTorch2.4+cu121）。不要把它误当成MASQuant的官方torch要求。具体依赖见每次环境和run记录。

公开作者配置文件与INSTALL说明不完全一致；本仓库固定commit和实际环境，不自行补写“论文完整环境锁”。

## 结果和脚本

当前脚本的便捷副本在`research/`；原始各轮脚本与其相邻配置、日志保留在`records/local-output/`及`records/results/`，历史压缩包的可发布成员展开在`records/archive-members/`。

入口示例：

```bash
# 只校验仓库文件，Python标准库即可
python tools/verify_repository.py

# 读取一个压缩的JSON/日志，不需要torch
python tools/read_record.py path/to/file.json.gz

# 复查反馈128题（先把相应.gz解压到所需文件名）
python research/audit_feedback128.py --stage /path/to/output-feedback128
```

真实服务器实验入口示例（路径由操作者替换）：

```bash
export MASQUANT_PROJECT=/path/to/masquant-repro
export EXPERIMENT=/path/to/experiment-stage
CUDA_VISIBLE_DEVICES=0 "$MASQUANT_PROJECT/.venv-fa312/bin/python"   "$EXPERIMENT/eval_feedback128.py" --root "$MASQUANT_PROJECT"   --stage "$EXPERIMENT" --arm feedback --output "$EXPERIMENT/feedback"   --gpu-cap-mib 15000
```

这些是复查/重建入口，不是一键重跑所有历史任务。历史脚本中仍有当时的目录约定；必须用其相邻注册清单核对模型、cache、S、CMC、mapping与helper哈希。不能混用其他轮次参数或把已有目录覆盖为新结果。

## 文件与压缩

- JSON/JSONL超过1MB及小参数使用gzip；解压后保留原逻辑内容，文本可能做UTF-8规范化与凭据脱敏。
- `manifests/files.json`映射来源→仓库路径，分别列原始SHA和公开SHA。公开内容有脱敏时两SHA不同。
- `manifests/archive-members.json`列历史归档及其成员是否纳入。
- `manifests/external-artifacts.json`列未纳入的权重、映射、数据/图片、缓存与其他二进制及原因。
- 原始模型从官方来源获取；3B使用的模型revision为66285546d2b821cf421d4f5eb2576359d3770cd3。
- 大型白化/CMC完整母库保留服务器；其路径/SHA见各阶段原始记录。不能从Git仓库单独重建一个可立即评测的全部模型而跳过这些外部材料。

不要求系统升级glibc或修改全局CUDA。下载、编译、校准、白化和评测是不同耗时步骤，运行前按日志判断当前实际步骤。
