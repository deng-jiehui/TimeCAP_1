# channel aware mixer：轻量 Channel-aware 关系建模

- 优先级：P2；工程成本：M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
当前时间 encoder 采用 PatchTST 风格 patch 表示，偏向 channel-independent 处理；Finance 的指数、VIX、商品、汇率以及 Weather 多气象变量之间可能存在跨变量关系。2026 同名 TimeCAP 研究 channel-aware pretraining，但其任务是 forecasting，不能直接视为事件分类证据。

## 假设与创新
在保留 per-channel temporal backbone 的同时加入低秩跨 channel mixer，可捕捉协同变化而避免完整全连接 attention 的开销。

## 实现方案
在 patch encoder 输出后加入 channel mixing：对每个 patch 位置应用低秩因子化矩阵 A·B 或小型 channel attention；可加入 residual + LayerNorm。不同数据集 channel 数不同，需使用 mask/padding 或数据集专属 mixer。

## 实验设计
比较独立通道、全量 channel attention、low-rank mixer、按领域分组 mixer；Finance 做 VIX/指数/商品/FX 组别消融。

## 消融与统计
rank∈{4,8,16}、mixer 层数 1/2、是否共享权重；报告 macro-F1、参数/FLOPs、吞吐和各类表现。

## 预期收益与风险
可能提升依赖跨变量关系的类别；风险是通道语义错配、样本少导致过拟合、不同数据集输入维度差异。

## 成本、优先级与失败判据
成本 M，P2，依赖 001。若只 Finance 获益，考虑 domain-specific 版本；若普遍退化，恢复 channel-independent 主干。

## 下一步
可与 009 多尺度分支结合，但先独立验证通道交互是否有贡献。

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
