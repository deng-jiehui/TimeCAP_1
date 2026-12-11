# frozen tsfm probe：MOMENT / UniTS / VQShape Frozen Probe

- 优先级：P2；工程成本：M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
当前仓库有 PatchTST-style encoder，但专用时间序列 foundation models 已提供跨域预训练表征。MOMENT、UniTS、VQShape 可作为纯时间侧强基线，避免只与 LLM/GPT baselines 比较。

## 假设与创新
冻结 TSFM 的表示加轻量 linear/MLP probe 可低成本测量其对七数据集事件分类的迁移能力。

## 实现方案
优先选模型官方 checkpoint 与官方 preprocessing；将每条历史窗口转换为其要求的长度/通道格式，记录 resampling、normalization 和 mask。冻结 backbone，抽取 pooled representation；训练 logistic regression 与小 MLP。不可把 forecasting checkpoint 未验证地当分类模型。

## 实验设计
与当前 encoder time-only、text-only、TimeCAP、传统分类基线比较。报告模型版本、预处理、显存、embedding extraction 时间和训练成本。

## 消融与统计
linear vs MLP probe、不同 pooling、冻结层输出；5 seeds。若有官方 classification head，另列结果，不与无头 probe 混为一谈。

## 预期收益与风险
主要提供更强对照和可能的提分上限；风险是领域差异、上下文长度不匹配、checkpoint license/依赖、通道语义丢失。

## 成本、优先级与失败判据
成本 M，P2，依赖 001。若 frozen probe 不优于现有 encoder，仍保留为负结果和算力基准；再决定是否值得微调。

## 下一步
仅对表现最好的一个 TSFM 做参数高效微调，不同时铺开多个模型。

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
