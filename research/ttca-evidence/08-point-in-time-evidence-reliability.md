# 08. Point-in-Time Evidence Reliability：外部证据时点与可靠性建模

- 优先级：P1；成本：M；状态：提案，未运行
- 依据：timecap_evidence_agent.py、timecap_agent_station_data.py、Evidence Agent README 对 issue time / vintage / prior-only 的要求。

## 问题

外部证据可能缺失、延迟发布、被修订或与预测目标时间不匹配。即使内容准确，若它在预测时点尚不可获得，也构成时间泄漏。当前系统记录来源和快照，但尚需把“证据是否及时、是否可用、是否可信”作为显式变量评估。

## 假设

引入 point-in-time evidence ledger 和 evidence reliability score，可减少过期/错时数据造成的负迁移，并让系统在低可靠证据下回退到原模型。

## 方法

每条证据记录：
- event_time / issue_time / valid_time / retrieved_at
- source/provider、revision/vintage、地域/站点匹配
- freshness age、缺失原因、是否回补修订
- 历史 source reliability（只能在校准期估计）

定义 reliability = f(freshness, vintage completeness, source calibration, spatial match, missingness)。先用规则版，再比较 source-calibrated logistic model。严格检查 issue_time ≤ prediction_origin。

## 实现

在 timecap_evidence_agent.py 的 Sources 与 query_context 输出增加统一 evidence envelope；timecap_station_agent.py 在融合前做时点校验。增加 replay auditor，逐条拒绝未来 vintage。保存原始响应 hash 与规范化证据 hash。

## 实验

比较 no external evidence、latest-vintage naive、strict point-in-time、strict + reliability weighting、strict + abstain/fallback。构造延迟/缺失/修订注入测试，不能只在干净样本上评估。

## 指标

Macro-F1、per-class recall、evidence coverage、stale evidence rate、future-vintage violation count（必须为 0）、fallback rate、source-wise calibration、外部请求耗时。

## 失败判据

若 reliability score 仅学习到“有数据就用”，未改善低质量证据下表现，则简化为严格过滤规则。任何未来信息违规都使该 run 作废。

## 成功标准

在相同 evidence coverage 下提升或保持预测质量，且 stale/future evidence 影响可追踪、可复现。
