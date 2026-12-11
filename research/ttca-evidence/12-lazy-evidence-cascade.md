# 12. Lazy Evidence Cascade：按需逐级获取证据

- 优先级：P1；成本：M；状态：提案，未运行
- 依据：staged_summary_train.py、staged_summary_score.py、class_exit_replay.py、residual_case_reader.py，以及 Evidence Agent 的 fallback 机制。

## 问题

为所有样本一次性生成 summary、调用 LLM、检索多条历史案例，可能浪费大量计算；简单样本无需昂贵证据，困难样本又可能需要更深层信息。

## 假设

采用逐级 cascade：先运行低成本时间序列模型，再按不确定性和预估收益请求 summary、历史案例或外部来源，可以在相同性能下显著降低平均成本。

## 方法

Stage 0：原始窗口 + 轻量 encoder。
Stage 1：只对边界/高不确定样本读取已有 summary embedding。
Stage 2：只对仍未解决样本检索历史案例。
Stage 3：只对高 VOI 样本查询外部证据或 LLM。
每一级输出 calibrated confidence 和 abstain signal；升级策略只由 source/validation 锁定阈值驱动。不能根据 final test 结果选择 cascade depth。

## 实现

整合 staged_summary_score.py 与 evidence_query_router.py；每个样本写入 stage_trace.jsonl，记录进入/退出阶段、证据来源、成本、决策。已有缓存必须带版本 hash。

## 实验

对照 all-evidence、encoder-only、固定两阶段、learned cascade、random escalation。按固定 cost budget 与固定 target performance 两种口径比较。

## 指标

Macro-F1、coverage、平均/最大 token、外部查询数、p50/p95 latency、每阶段样本占比、升级后增益、升级后伤害。

## 风险与失败判据

级联误差会累积：早期模型若过度自信，困难样本可能永远不升级。加入 low-confidence recall audit；若固定成本下性能不优于单阶段模型，停止增加层级。

## 成功标准

同等 F1 下显著降低平均调用/查询成本，并保证难例召回不下降。
