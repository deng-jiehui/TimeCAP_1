# rolling origin distribution shift：Rolling-origin 与 Distribution Shift 评测

- 优先级：P1；工程成本：M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
Weather、Finance、Healthcare 均具有时间非平稳性；单一 60/20/20 切分可能让结果依赖某个特定 test 时段。TS-RAG 等近期工作强调分布漂移下检索与适应的价值。

## 假设与创新
模型在单一时间段的高分不一定跨 regime 稳定；rolling-origin 可暴露模型退化并识别方向是否只对某个时期有效。

## 实现方案
构造多个按时间递增的 train/val/test 窗口，严格遵循因果顺序；每折保存边界与 hash。对输入特征/embedding 计算均值方差漂移、PSI 或 MMD（作为诊断，不当性能指标）。

## 实验设计
在原始 split 与 3–5 个 rolling origins 上评估 TimeCAP、encoder、主要候选创新。报告 fold mean/std、worst-fold macro-F1、每类召回和 drift 指标。

## 消融与统计
比较不同训练窗口长度、是否 expanding window；按时间块 bootstrap。不得把未来 fold 数据加入早期训练。

## 预期收益与风险
主要提高结论稳健性并发现 regime-specific failure；代价是训练/评估次数增加，早期 fold 样本较少。

## 成本、优先级与失败判据
成本 M，P1，依赖 001。若方向仅在单 fold 有效，降级为 regime-specific hypothesis，不报告普遍提升。

## 下一步
将稳定的 rolling-origin 协议纳入正式实验模板。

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
