# 09. Evidence Query Value-of-Information：主动查询的价值评估

- 优先级：P1；成本：M；状态：提案，未运行
- 依据：Evidence Agent 已支持按任务与时点查询来源；Station Agent 采用缺少合格预报时回退原 v1。

## 问题

当前 Evidence Agent 能查询信息，但“何时查询、查询哪个来源、查询是否值得成本”还可进一步优化。无差别查询会增加 API latency、外部服务成本，并可能引入低质量证据。

## 核心假设

根据当前模型不确定性、证据缺失状态和来源历史可靠性估计 query value，可只对有望改变决策的样本调用昂贵来源。

## 方法

对每个候选 query q 估计：
VOI(q|x)=E[decision utility after evidence]-current utility-query cost。
初版不做复杂生成式规划：以校准期历史 query outcomes 训练轻量 logistic/GBM 估计“该来源是否改变正确决策”。只有 VOI 超过 source-calibrated threshold 才请求。

查询策略分三层：免费本地特征 → 低成本来源 → 高成本 LLM/外部 API。证据不足时 abstain/fallback，不伪造数据。

## 实现

在 timecap_evidence_agent.py 增加 query planner interface；新增 evidence_query_router.py，支持模拟查询成本、cache hit、timeout、provider quota。所有 query 选择必须基于 prediction-origin 可见特征。

## 实验

对照 always-query、never-query、uncertainty-only query、source reliability query、learned VOI cascade。先离线重放已有快照，之后才做 prospectively collected evidence。

## 指标

同等 Macro-F1 下 query count、外部成本、token 数、p50/p95 latency；同等预算下 F1、coverage、fallback rate。分别报告每种来源和每个 domain。

## 风险与失败判据

历史证据查询日志可能存在选择偏差：未查询样本没有反事实结果。需用小规模随机化 exploration subset 估计因果 query value，且 exploration 不触碰 final test labels。若 VOI 估计只是在复述 entropy，不增加成本效益则不保留。

## 成功标准

在固定查询预算下获得更高预测 utility，或在不降低性能的情况下显著减少昂贵查询。
