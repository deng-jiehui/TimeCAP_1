# TimeCAP_1 研究实验路线图

> 研究设计文档；不代表实验已运行或性能已提升。基于仓库当前公开实现与 2026-12-11 前可核验论文整理。请先阅读各实验卡，再按阶段执行。

## 项目定位与诊断

TimeCAP_1 面向多变量历史时间序列的离散未来事件预测，覆盖 Weather（NY/SF/Houston）、Finance（S&P 500/Nikkei）和 Healthcare（Mortality/Positive）。原始 TimeCAP 的核心流程是 LLM contextualization（序列转摘要）+ in-context augmentation + LLM event prediction。仓库已有 released predictions 离线评测、encoder 和 baselines。

已观察到的优先问题：
1. `encoder/result_utils.py` 的时间顺序切分约为 60/20/20，但滑窗的原始观测范围是否跨 split 重叠需要审计；目前只能称为泄漏风险，不能直接断言泄漏。
2. Weather / Finance 的 P1 prompt 要求摘要不写数值，而 Finance 事件阈值为 ±1%，Healthcare 阳性率阈值为 6.26%；自然语言摘要可能丢失判别边界。
3. encoder 使用 PatchEmbedding / Transformer，默认 patch_len=16、stride=8；文本 embedding 投影后复制到变量维并与时间 patch 拼接，尚未显式建模样本级 modality gate 或 channel interaction。
4. released predictions 多为离散标签，且不同 baseline 置信度输出不一致；因此 AUROC/AUPRC/ECE/Brier 的横向比较受限。仓库文档也指出本地 released in-context 结果不等于论文 Table 2。
5. 单一固定时间切分不足以刻画非平稳领域的跨时期泛化。

仓库证据入口：[README](../README.md) · [复现说明](../docs/REPRODUCTION.md) · [Table 2 对照说明](../docs/TIMECAP_TABLE2_COMPARISON.md) · [encoder](../encoder/model.py) · [split utilities](../encoder/result_utils.py) · [实验目录约定](../experiments/README.md)。

## 15 个候选方向总览

| ID | 方向 | 目标 | 优先级 | 估计成本 | 依赖 |
|---|---|---|---|---|---|
| 001 | 时间切分与窗口泄漏审计 | 可信评测 | P0 | S | 无 |
| 002 | 概率校准与阈值优化 | 提分/可信度 | P0 | S | 001 |
| 003 | 检索式 ICL 示例选择 | 提分 | P1 | M | 001 |
| 004 | 时间-文本双模态检索 | 提分/稳健 | P2 | M | 003 |
| 005 | 数值保持的结构化 contextualization | 提分 | P1 | S-M | 无 |
| 006 | 摘要一致性与轻量蒸馏 | 提效 | P2 | M-L | 005 |
| 007 | 不确定性感知门控融合 | 提分 | P1 | S-M | 002 |
| 008 | Channel-aware 关系建模 | 提分 | P2 | M | 001 |
| 009 | 多尺度 patch 与频率分支 | 提分 | P2 | M | 001 |
| 010 | TSFM frozen embedding probe | 强基线/提分 | P2 | M | 001 |
| 011 | 时间-文本-标签对比对齐 | 提分 | P3 | M-L | 005,007 |
| 012 | 类别不平衡与代价敏感目标 | 提分 | P0 | S | 001 |
| 013 | Rolling-origin 与漂移评测 | 稳健/可信 | P1 | M | 001 |
| 014 | 不确定性感知级联推理 | 提效 | P2 | M | 002,007,010 |
| 015 | 多种子、block bootstrap 与实验登记 | 可信/提效 | P0 | S-M | 001 |

成本：S=1–2 工程日；M=3–7 工程日；L=1–3 周（不含长训练/API 等待）。仅为工程粗估，需按实际环境修订。

## 建议执行顺序

**阶段 A（先保证实验可信）**：001 → 015 的最小登记实现；并行做 012、002。若 001 发现 split 方案需修订，所有模型比较都应使用新 split manifest 重跑，不得混用旧/新 test。
**阶段 B（TimeCAP 核心机制）**：003、005、007。三者分别针对 ICL 样本质量、摘要信息损失、静态模态融合。
**阶段 C（扩大泛化上限）**：004、009、010、013、008。
**阶段 D（效率与联合方法）**：006、011、014。仅在单项方法已稳定后做组合，避免无法归因。

## 统一实验协议

- 固定原始数据版本、时间排序、window_size、标签构造规则；保存 split manifest、样本原始时间索引和数据哈希。
- 所有 retrieval 的候选库仅允许 train；validation 用于超参/阈值/校准；test 只做最终一次评估。禁止用 test 标签参与检索或选择。
- 训练型方法至少 5 个 seed；报告 mean±std。时间相关样本用 moving/block bootstrap 或按时间块配对检验，不能把高度重叠窗口当 IID。
- 主指标：macro-F1；同时报告 per-class precision/recall/F1、accuracy、micro-F1。概率方法额外报告 AUROC、AUPRC、ECE、Brier、NLL。效率报告 wall-clock、峰值显存、LLM calls、输入/输出 tokens、成本。
- 同时报告固定官方 split 和 purged/rolling-origin 结果；任何指标必须注明 split、阈值、模型版本和置信度是否可用。
- 每次实验在 `experiments/<id>-<slug>/` 建独立目录；配置、日志、预测和摘要放入 `artifacts/`，不要提交大模型权重、缓存或原始生成数据。此研究目录只放方案，不改训练代码和既有结果。

## 关键论文与资源

- TimeCAP (AAAI 2025), *Learning to Contextualize, Augment, and Predict Time Series Events with Large Language Model Agents*: https://arxiv.org/abs/2502.11418
- PatchTST (ICLR 2023): https://openreview.net/forum?id=Jbdc0vTOcol
- TimesNet (ICLR 2023): https://openreview.net/forum?id=ju_Uqw384Oq
- One Fits All / GPT4TS (2023): https://arxiv.org/abs/2302.11939
- Time-LLM (2023): https://arxiv.org/abs/2310.01728
- MOMENT (2024): https://arxiv.org/abs/2402.03885
- UniTS (NeurIPS 2024): https://proceedings.neurips.cc/paper_files/paper/2024/file/fe248e22b241ae5a9adf11493c8c12bc-Paper-Conference.pdf
- VQShape (NeurIPS 2024): https://proceedings.neurips.cc/paper_files/paper/2024/hash/a7c57c8942b7d2adba1ac615ba0e60b9-Abstract-Conference.html
- In-context Time Series Predictor (ICLR 2025): https://proceedings.iclr.cc/paper_files/paper/2025/hash/c699878945bbc2380ea9f421337bea93-Abstract-Conference.html
- In-Context Fine-Tuning for Time-Series Foundation Models (ICML 2025): https://proceedings.mlr.press/v267/faw25b.html
- TS-RAG (NeurIPS 2025): https://proceedings.neurips.cc/paper_files/paper/2025/hash/eed25c037bc08afcbefab6f7a6b700e0-Abstract-Conference.html
- 2026 同名 TimeCAP（channel-aware forecasting，非本仓库事件分类模型）: https://github.com/RCR-LYY/TimeCAP

论文给出的是研究动机和可借鉴方法，不构成本项目性能提升证据。2026 同名工作与 AAAI 2025 事件预测 TimeCAP 不是同一方法，引用时务必区分。
