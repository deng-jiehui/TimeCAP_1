# 06. Evidence-State Mediated Collaboration：结构化证据状态驱动双向协作

- 优先级：P1；成本：M-L；状态：提案，未运行
- 依据：CONFLICT_AWARE_LLM_TTA_PILOT 中 reflection/verifier/vote 退化；encoder-critic harness 已有 structured packet。

## 问题

14 个 conflict pilot 样本中 initial LLM accuracy=0.7857，而 encoder=0.2143；direct reflection、conflict-aware reflection、source verifier、majority vote 均低于 initial LLM。说明直接要求 LLM 二次选 source 容易被显眼的 encoder 概率误导，也可能破坏已经正确的预测。

## 核心假设

LLM 不直接决定“选 Encoder 还是 LLM”，而是抽取可核验的 Evidence State；一个独立、保守的融合器再结合历史可靠性决定是否修正。这样把生成式解释与决策权分开。

## 方法设计

LLM 输出固定 schema：
- temporal_trend：上升/下降/平稳及证据片段
- volatility_regime：低/中/高
- reversal_or_shift：是否存在反转/突变
- evidence_consistency：与当前 summary/数值统计是否一致
- missing_or_conflicting_evidence：缺失证据
- recommendation：keep / switch / abstain
- confidence 与理由字段

LLM 不直接覆盖最终 label。将 evidence state 编码成低维特征，送入 source-trained adoption utility model；只有净收益下界大于 0 才 switch。

## 实现

扩展 run_ttca_encoder_critic_harness.py 的 tool_packet 与 schema validator；新增 evidence_state_router.py。保存原始响应、解析结果、schema 版本和 prompt hash。加入 adversarial tests：矛盾字段、无证据高置信、格式错误时必须回退 keep_initial。

## 实验

对照 initial LLM、direct reflection、现有 critic harness、evidence-state + fixed gate、evidence-state + learned utility gate。先做大于 14 样本的 validation pilot，再锁定协议跑七数据集 final。

## 指标与消融

Macro-F1、correct-to-wrong / wrong-to-correct、abstention rate、schema validity、evidence factuality 人工盲评、API tokens/latency。消融是否显示 encoder probs、是否显示 source reliability、是否提供 structured temporal stats、是否允许 LLM 输出 switch recommendation。

## 风险与失败判据

LLM evidence state 可能是事后合理化而非真实证据；不能仅凭解释流畅度判定正确。若 schema 信息不能在 source OOF 上预测 helpful/harmful utility，停止把它作为核心路由特征。

## 成功标准

相对 initial LLM 减少 right-to-wrong switches，并在至少多个数据集上产生正向净修正；错误解析必须安全回退。
