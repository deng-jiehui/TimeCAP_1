# probability calibration threshold：概率校准与验证集阈值优化

- 优先级：P0；工程成本：S
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
released predictions 主要为离散标签，baseline 置信度格式不统一；现有离线评估以 accuracy、micro-F1、macro-F1 为主，限制排序能力和校准分析。

## 假设与创新
部分错误来自决策阈值或过度/不足置信，而非表征本身。保留 logits/probabilities，使用 validation-only calibration 和 threshold selection，避免在 test 上调参。

## 实现方案
在 encoder 评估路径保存 raw logits、softmax probabilities、sample id；新增 calibration utility：temperature scaling（多分类）、Platt/vector scaling（视样本量）、二分类阈值搜索。对只有 hard label 的 LLM baseline 明确标记 confidence unavailable，不伪造概率。

## 实验设计
比较原始 argmax/0.5、temperature scaling、validation macro-F1 最优阈值、balanced accuracy 最优阈值。每个数据集独立调参；同一 validation split 选择参数，test 只评一次。

## 消融与统计
报告 macro-F1、per-class F1、AUROC、AUPRC、ECE、Brier、NLL；对阈值做 bootstrap 稳定性区间。对多分类可比较 one-vs-rest calibration。

## 预期收益与风险
可能提升 F1，尤其不平衡二分类；也可能只改善校准而不改变 argmax。小 validation 集易过拟合阈值，需报告阈值跨 seed 波动。

## 成本、优先级与失败判据
成本 S，P0，依赖 001。若阈值提升在多个时间 fold/seed 不稳定，默认保留 argmax，只报告校准结果。

## 下一步
把概率输出协议扩展到支持 confidence 的 baseline；hard-label 模型单独列组，避免不公平比较。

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
