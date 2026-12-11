# 07. Structured Temporal Evidence Packet：结构化时序证据包

- 优先级：P1；成本：S-M；状态：提案，未运行
- 依据：TTCA encoder critic 的 multiscale_signals；TimeCAP-faithful prompt 当前只输入 gpt_summary；Evidence Agent 已有结构化查询输入。

## 问题

纯文本 summary 可能丢失事件阈值附近的幅度、短期反转和波动状态。把原始长序列直接塞给 LLM 又会增加 token、噪声和格式复杂度。

## 假设与创新

从当前历史窗口确定性提取紧凑、多尺度、单位明确的统计证据，和文本摘要并列输入，可提高 LLM 在边界样本上的判断质量，并为 TTCA utility router 提供可解释特征。

## 方法

每个变量计算：
- last value、全窗口 change / std
- recent-quarter change / std
- recent-vs-early mean difference / std
- rolling volatility、range、robust slope
- extrema timing、missingness
- 对业务阈值的 signed margin（只使用窗口内历史数据）

按 domain 使用独立 schema；Finance 需严格区分 return label threshold 和特征可见性；Weather 不得把未来观测统计写入 packet。

## 实现

扩展 run_ttca_encoder_critic_harness.py 的 multiscale_signals，抽成 shared temporal_evidence.py；TimeCAP prompt runner 可通过开关添加 JSON packet。每个字段记录计算窗口、单位、缺失标记与版本。

## 实验

对照 summary-only、stats-only、summary+stats、summary+stats 去除 threshold margin、summary+stats 随机打乱字段。相同模型、温度、样本 IDs 和 token budget；先七任务小规模，再对显著获益领域扩展。

## 指标

Macro-F1、per-class F1、AUROC、token 数、API latency、边界样本表现、LLM 输出的事实错误率。做字段级 ablation 与 token-matched comparison。

## 风险

统计字段可能编码标签规则，若规则直接泄露目标则构成 leakage。必须证明每项统计只来自预测时刻前可用的历史窗口。过度丰富的 packet 也可能让 LLM 依赖噪声。

## 成功标准

在 token-matched 条件下，summary+stats 稳定优于 summary-only，并改善边界样本表现；否则保留为 critic 特征而非 prompt 内容。
