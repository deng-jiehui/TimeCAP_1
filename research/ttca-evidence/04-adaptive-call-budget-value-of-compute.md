# 04. Adaptive Call Budget：按样本价值分配 LLM 计算预算

- 优先级：P1；成本：M；状态：提案，未运行
- 依据：Streaming TTCA 中 100% call 低于低/中预算平台；固定预算不适配不同 target。

## 问题与假设

固定 30%/50% 预算忽略样本间调用价值差异，也无法适应不同 target 的专家优势。假设以预估边际收益除以调用成本的值，能在相同 API 预算下获得更高性能。

## 方法

估计 VOI_i=E[Δutility_i|x_i]/(token_cost_i+latency_cost_i)。先用 source OOF 数据拟合 call utility，再按 source-calibrated threshold 逐样本触发；不允许 target 全量排序。加入 token bucket：预算耗尽时采用 encoder 默认结果。

把 budget 作为资源约束，不用 target test label 选择最优点。分别报告 10/20/30/50/100% source-calibrated operating points。

## 实现

新增 value_of_compute.py；接入 run_ttca_sparse_call_gate.py。记录预计 token、实际 token、请求失败/重试和超时。call 与 adoption 分开打点。

## 对照

固定 source-threshold uncertainty、固定预算 top-k（仅 transductive replay）、VOI threshold、random call、always-call。top-k 只能作不可部署上界对照。

## 指标与消融

Macro-F1 vs actual call rate、F1 per 1k tokens、cost-adjusted utility、p50/p95 latency、超时回退率。消融 utility 模型、token cost、硬预算、按域成本。

## 风险与失败

如果 VOI 只是重现 entropy 排序，或在同等实际 token 成本下无改善，不增加复杂度。调用失败不能当作随机缺失而不报告。

## 成功标准

相同 API 成本下提升 Macro-F1，或相同 F1 下减少 LLM calls/tokens；所有决策保持逐样本因果。
