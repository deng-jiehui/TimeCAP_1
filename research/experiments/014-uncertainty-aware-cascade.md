# uncertainty aware cascade：不确定性感知级联推理

- 优先级：P2；工程成本：M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
TimeCAP 的 LLM contextualization/prediction 调用成本较高；本地 encoder 可提供较低成本预测。若置信度可靠，可让简单样本走本地模型，困难样本调用 LLM。

## 假设与创新
校准后的本地不确定性可作为路由信号，在限定性能损失下显著减少 LLM calls、tokens 和延迟。

## 实现方案
使用 002 的 calibrated probabilities；计算 entropy、margin 或 conformal set size。阈值只在 validation 上选。低不确定样本接受本地预测，高不确定样本走 TimeCAP；记录每个样本路由原因、预测来源和成本。

## 实验设计
对照全量 LLM、全量 encoder、cascade。绘制 macro-F1 vs LLM-call-rate、token cost、p50/p95 latency Pareto 曲线；阈值扫描从 0–100% call rate。

## 消融与统计
entropy vs margin vs conformal uncertainty；不同路由阈值；报告各类别被升级比例和错误分布。

## 预期收益与风险
核心是提效，不保证提分。风险是模型对错误样本过度自信、validation 阈值漂移、LLM fallback latency 尾部较长。

## 成本、优先级与失败判据
成本 M，P2，依赖 002、007/010。若同等 macro-F1 下调用率没有明显下降，或少数类错误被本地路由放大，则不部署。

## 下一步
先离线模拟路由，确认指标与成本，再考虑在线实现。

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
