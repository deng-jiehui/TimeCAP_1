# dual modal retrieval mmr：时间-文本双模态检索与多样性重排

- 优先级：P2；工程成本：M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
TimeCAP 每个样本既有原始时间序列，也有 GPT summary；只用单一模态检索可能忽略另一模态中有用的事件语义。TS-RAG 的检索增强思路可迁移为事件预测上下文检索，但其 forecasting 任务与本项目不同。

## 假设与创新
融合 time similarity 与 text similarity，再用 MMR 控制近重复示例，可同时提高相关性和覆盖度。

## 实现方案
继承 003 的 train-only index。定义 score=α·cos(z_time_q,z_time_i)+(1-α)·cos(z_text_q,z_text_i)；对候选池先取 top-M，再用 MMR=λ·relevance-(1-λ)·max redundancy 选 k。缺失摘要时退化到时间模态。

## 实验设计
比较 time-only、text-only、late fusion α∈{0.25,0.5,0.75}、MMR λ∈{0.3,0.5,0.7}；固定 k 和 token budget。报告 macro-F1、每类 recall、上下文 token 数、检索耗时。

## 消融与统计
去掉 MMR、不同候选池 M、不同 α；按数据集和领域报告。对比差值用时间块 bootstrap。

## 预期收益与风险
预期提高检索多样性/语义相关性；风险是 summary hallucination、模态相似度尺度不一致和计算成本增加。

## 成本、优先级与失败判据
成本 M，P2，依赖 003。若 text 模态带来退化，检查 summary 噪声与时间泄漏；只保留在多数据集稳定获益的配置。

## 下一步
可将检索结果用于 014 级联或作为 011 对比学习正样本，但需独立验证。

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
