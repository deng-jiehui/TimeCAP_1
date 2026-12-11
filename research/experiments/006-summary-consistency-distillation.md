# summary consistency distillation：多摘要一致性与轻量蒸馏

- 优先级：P2；工程成本：M-L
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
TimeCAP 的摘要是两个 LLM 阶段之间的中间表示；单次生成可能存在随机性、措辞差异和统计遗漏。重复调用虽能筛选，但会提高推理成本。

## 假设与创新
用多候选一致性选择建立 teacher targets，再训练轻量 summarizer 或结构化规则模型，可降低在线 LLM 调用量并控制摘要方差。

## 实现方案
基于 005 的统计卡，对每个训练样本离线生成 2–3 个受控 prompt/temperature 摘要；用统计事实覆盖率、矛盾检测和 sentence embedding consistency 打分。只把通过质量门槛的 train 样本作为蒸馏数据；训练小型 T5/encoder-decoder 或规则模板模型。

## 实验设计
比较 single LLM、multi-sample best-of-N、small distilled model、deterministic stats+template。测试集只做一次盲评；记录每样本 latency、tokens、成本和摘要质量。

## 消融与统计
候选数 N、质量阈值、蒸馏目标（纯文本/文本+结构字段）；抽样人工盲评 factuality、coverage、consistency，并测下游 macro-F1。

## 预期收益与风险
主要提效：减少 API calls、延迟和成本；提分不是必然。风险包括 teacher bias、训练数据规模不足、自动质量分数与人工质量不一致。

## 成本、优先级与失败判据
成本 M-L，P2，依赖 005。若蒸馏摘要下游 F1 明显下降且成本节省不足以接受，则保留为离线缓存策略，不替换主模型。

## 下一步
先用小子集验证质量筛选与蒸馏可行性，再扩大到七数据集。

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
