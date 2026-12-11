# uncertainty gated multimodal fusion：不确定性感知门控跨模态融合

- 优先级：P1；工程成本：S-M
- 状态：研究提案，尚未运行
- 适用范围：TimeCAP_1 七个事件预测数据集（按可用性逐步扩展）

## 核心问题与证据
encoder/model.py 的时间 patch 表征与文本 embedding 采用投影后复制并拼接的静态融合；没有明确机制按样本判断应信任原始序列还是摘要。

## 假设与创新
由时间和文本表示及其差异预测样本级 gate，使可靠模态权重随样本变化。引入 uncertainty feature 可避免对噪声摘要过度信任。

## 实现方案
先统一两模态 pooled embedding；gate=sigmoid(MLP([h_t,h_s,abs(h_t-h_s),u_t,u_s]))，fused=g*h_t+(1-g)*h_s。u 可由 validation-calibrated entropy 或 dropout variance 估计；先做无 uncertainty 的轻量 gate，再做 uncertainty-aware 版本。保持参数增量可控并兼容缺失模态。

## 实验设计
对照 time-only、text-only、原 concat、simple gate、uncertainty gate、cross-attention。按七数据集报告 macro-F1、参数量、训练时间和 gate 分布。

## 消融与统计
移除 |h_t-h_s|、移除 uncertainty、固定 gate、随机 gate；至少 5 seeds。检查 gate 是否与模态质量/错误率相关，而不是坍缩到常数。

## 预期收益与风险
可能改善模态互补和坏摘要鲁棒性；风险是 gate 过拟合、uncertainty 未校准、维度对齐不公平。

## 成本、优先级与失败判据
成本 S-M，P1，依赖 002。若 gate 熵坍缩或不优于 concat，检查正则化、模态 dropout 与表示尺度。

## 下一步
稳定后再与 005、003 组合，联合结果需独立消融。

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
