# structured numeric contextualization：数值保持的结构化 contextualization

- 优先级：P1；工程成本：S-M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
README 中 Weather/Finance P1 prompt 要求摘要不写数值；Finance 事件标签由 ±1% 阈值定义，Healthcare prompt 提到阳性率平均阈值 6.26%。自然语言摘要可能保留趋势却丢失阈值附近的幅度信息。

## 假设与创新
LLM 文字摘要 + 确定性数值卡片比纯自然语言摘要更完整。将数值计算从 LLM 生成中分离，减少幻觉并保留事件判别量。

## 实现方案
在 P1 数据预处理侧新增 statistics card：窗口末值、均值/标准差、线性 slope、range、波动率、last-value z-score、相对业务阈值的 margin、局部 change point（仅使用窗口内数据）。单位、方向和缺失值显式标注。提示词要求文字摘要不猜测统计量，预测 prompt 同时接收 text 与 JSON card。

## 实验设计
比较 text-only、stats-only、text+stats、text+stats 去掉 threshold margin。七数据集均测；金融阈值 margin 需严格按标签定义核验，医疗阈值按原始标签构造复核。

## 消融与统计
逐项去掉 slope/volatility/margin/change point；报告 macro-F1、per-class F1、错误样本边界分布、token 与 API 成本。多 seed/time-block bootstrap。

## 预期收益与风险
最直接的目标是减少关键数值信息丢失，可能提升阈值附近样本召回；风险是泄露标签定义或错误计算统计量。所有统计特征必须仅从历史窗口计算。

## 成本、优先级与失败判据
成本 S-M，P1。若 stats-only 胜出说明语言摘要增益有限；若 hybrid 无提升，检查 prompt token 顺序、单位和标签阈值对齐。

## 下一步
将高质量结构化摘要作为 006 蒸馏目标，并用于 011 对齐。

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
