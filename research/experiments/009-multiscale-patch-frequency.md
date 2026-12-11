# multiscale patch frequency：多尺度 Patch 与频率分支

- 优先级：P2；工程成本：M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
encoder/model.py 默认 patch_len=16、stride=8；Weather 小时级、Finance 交易日、Healthcare 周级数据的有效周期和事件尺度不同。TimesNet 说明多周期结构值得建模，但不能据此推定本数据集必然提升。

## 假设与创新
多尺度 patch 能同时保留短时突变和长期趋势；轻量频率特征可补充周期/波动信息。

## 实现方案
先做 per-domain patch_len 网格 {4,8,16,32}、stride 按 patch_len/2；再实现并行尺度分支并投影到共同维度。可选 rFFT 分支，仅保留低频幅值/相位统计，避免复杂频域 Transformer。

## 实验设计
阶段一单尺度 grid；阶段二双尺度组合（4+16、8+32 等）；阶段三加频率分支。对照原 patch_len=16。固定训练预算和参数量近似匹配。

## 消融与统计
分别去掉短/长尺度、去掉频率分支；报告 macro-F1、训练吞吐、峰值显存。按领域观察最优尺度是否不同。

## 预期收益与风险
可能改善不同时间粒度事件识别；风险是多分支参数增加、短序列 padding、频率特征对非平稳序列不稳。

## 成本、优先级与失败判据
成本 M，P2，依赖 001。若更大 patch 或多尺度无稳定收益，保留最优单尺度配置而非继续加复杂度。

## 下一步
仅在多尺度证据稳定后再与 008 做交互实验。

## undefined
undefined

## undefined
undefined

## 相关参考
- TimeCAP (AAAI 2025): https://arxiv.org/abs/2502.11418
- PatchTST (ICLR 2023): https://openreview.net/forum?id=Jbdc0vTOcol
- TimesNet (ICLR 2023): https://openreview.net/forum?id=ju_Uqw384Oq
- MOMENT (2024): https://arxiv.org/abs/2402.03885
- UniTS (NeurIPS 2024): https://proceedings.neurips.cc/paper_files/paper/2024/file/fe248e22b241ae5a9adf11493c8c12bc-Paper-Conference.pdf
- In-context Time Series Predictor (ICLR 2025): https://proceedings.iclr.cc/paper_files/paper/2025/hash/c699878945bbc2380ea9f421337bea93-Abstract-Conference.html
- TS-RAG (NeurIPS 2025): https://proceedings.neurips.cc/paper_files/paper/2025/hash/eed25c037bc08afcbefab6f7a6b700e0-Abstract-Conference.html

> 引用论文提供方法动机，不代表其结论可直接迁移到 TimeCAP_1。所有预期收益均为待验证假设。
