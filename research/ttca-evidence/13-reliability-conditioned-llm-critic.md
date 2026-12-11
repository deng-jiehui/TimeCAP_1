# 13. Reliability-conditioned LLM Critic：可靠性条件化的 LLM 诊断器

- 优先级：P2；成本：M；状态：提案，未运行
- 依据：CONFLICT_AWARE_LLM_TTA_PILOT 的二次反思失败，以及 run_ttca_encoder_critic_harness.py 的现有工具包。

## 问题

冲突样本不天然是错误样本。小样本 pilot 中初始 LLM 明显优于 encoder，source_verifier 甚至全部选了 encoder；说明把 encoder 概率直接展示给 LLM 会形成错误锚定。单纯 conflict trigger 或 reflection 不可靠。

## 假设

将来源的历史可靠性画像转化为不带偏见的 compact evidence profile，并要求 LLM 做证据核查而非 source voting，可降低错误修改。

## 方法

向 LLM 展示：
- 当前 summary 与结构化时序证据；
- encoder 与 LLM 在相似 source reliability bucket 的历史表现；
- retrieval neighborhood 的标签纯度与样本数；
- 缺失/冲突证据。

不展示可能造成锚定的完整 encoder probability vector；可做隐藏概率、只展示 entropy bucket 的对照。LLM 输出 claim/evidence pairs 和 keep/switch/abstain。最终决策由外部 utility gate 完成，LLM 不能自行覆盖预测。

## 实现

扩展 run_ttca_encoder_critic_harness.py 的 tool_packet、prompt builder、parse validator。增加 counterfactual prompt arm，确保相同样本、相同模型、相同 token budget。

## 实验

至少 200+ conflict cases，按数据集和时间区间分层抽样；先 validation 锁定 prompt，再在 final_test 盲测。对照 initial LLM、reflection、probability-visible critic、reliability-profile critic、evidence-state critic。

## 指标

Right-to-wrong、wrong-to-right、net correction、Macro-F1、evidence citation precision、schema validity、tokens/cost。按 source reliability bucket 分层。

## 风险与失败判据

LLM 可能迎合 reliability profile 或编造证据；必须做证据字段核验。若净修正不显著为正，或 right-to-wrong 增加，保留为诊断而非主方法。

## 成功标准

在独立大样本上相对 initial LLM 提高净修正，并且错误修正风险受 utility gate 控制。
