# 02. Expected Switch Utility Router：学习切换的期望净收益

- 优先级：P0；成本：M；状态：提案，未运行
- 依据：Reliability-Formula Diagnostic；run_ttca_expert_selection_suite.py。

## 要解决的问题

现有诊断将切换收益定义为 g_i=1[LLM correct]-1[encoder correct]，目标是估计 U_i=E[g_i|x_i]。当前通用标量 source_gain_x_uncertainty 的 helpful-vs-harmful AUC 为 0.683，说明有信号但不能稳定区分样本级收益。固定阈值会在 Weather SF 和 Healthcare Mortality 等目标上产生不同程度的负迁移。

## 核心假设

把 call utility 与 adoption utility 分开建模，并用严格 source-only 的 out-of-fold 预测训练小型效用模型，可比手工乘积特征更准确预测调用和采纳是否值得。

## 方法设计

定义两个模型：
- Call utility C(x)=P(LLM call 能带来正收益 | encoder-side features)，只能使用调用前可见特征。
- Adoption utility A(x)=P(LLM switch helpful | called, conflict, source reliability features)。

特征候选：encoder entropy、top-1 margin、跨 seed disagreement、最近邻标签 purity、source-domain calibration bucket、task type、当前样本时序统计量。Adoption 可加入 LLM confidence（仅当真实可用）、预测类别对、retrieval geometry。训练标签由 source split 上专家正确性构造，target labels 只作最终评估。

用 Logistic Regression、GAM/Explainable Boosting、浅层 GBDT 比较；主方法优先可解释 logistic/GAM。概率输出做 calibration。

## 代码改动

扩展 run_ttca_expert_selection_suite.py，新增 expected_utility_router.py 与 OOF 数据导出器。必须按 source dataset 分组交叉拟合，避免同一时间相邻窗口同时进入训练/验证。写入 feature manifest 和训练来源列表。

## 实验设计

对照 source-threshold、encoder_only_logreg_call_gate、risk_coverage_source_threshold、oracle（上界）。按 leave-one-dataset-out 评估；每个 target 仅使用其他 source 的 OOF 数据。

## 指标与消融

AUC helpful/harmful、Brier、ECE、utility calibration slope、Macro-F1、call rate、correct/harmful switches、oracle-gap capture。消融跨 seed disagreement、retrieval purity、time stats、domain ID。至少 5 seeds 与 rolling folds。

## 风险与失败判据

主要风险是 source-target calibration shift；不能把 source AUC 当 target 性能。若 LODO 收益只来自一个 domain 或置信区间覆盖 0，应退回固定 source-threshold。不得用 target test labels 选择特征/模型/阈值。

## 成功标准

在严格 LODO 上稳定优于现有手工 source-threshold risk-coverage 曲线，且 per-dataset harmful switch 不显著增加。
