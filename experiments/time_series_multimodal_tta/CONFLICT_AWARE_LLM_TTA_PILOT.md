# Conflict-Aware LLM TTA Pilot

记录日期：2026-06-11

本文档记录第一次 conflict-aware LLM TTA 小实验。这个实验的目的不是追求大指标，而是验证一个叙事假设：

```text
encoder 与 in-context LLM 不一致的样本，是否适合让 LLM 在 test time 做仲裁或生成 evidence-state？
```

当前结果显示：这个假设需要更谨慎。至少在本次小样本中，初始 in-context LLM 在冲突样本上反而明显强于 encoder，很多二次反思、source verifier 和多数 vote 会过度切换到 encoder，导致性能下降。

## 代码入口

使用已有脚本：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_conflict_reflection_pilot.py
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/conflict_reflection_pilot/conflict_story_probe_7ds_c2_a0_sc3_structts_seed2026/
```

日志：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/conflict_reflection_pilot/logs/conflict_story_probe_7ds_c2_a0_sc3_structts_seed2026.log
```

## 实验设置

数据集：

```text
finance_sp500
finance_nikkei
weather_ny
weather_sf
weather_hs
healthcare_positive
healthcare_mortality
```

每个数据集选择：

```text
2 encoder/LLM conflict samples
0 agreement samples
total = 14 samples
```

初始 LLM 源：

```text
released TimeCAP in-context prediction
```

encoder 源：

```text
MyStructuredModel + static evidence-context adapter
```

API 模型：

```text
OPENAI_BASE_URL from .env
OPENAI_MODEL from .env
```

运行命令：

```bash
CUDA_VISIBLE_DEVICES=1 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_conflict_reflection_pilot.py \
  --datasets finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality \
  --conflict_per_dataset 2 \
  --agreement_per_dataset 0 \
  --run_name conflict_story_probe_7ds_c2_a0_sc3_structts_seed2026 \
  --device cuda:0 \
  --prompt_mode price_plus_summary \
  --summary_chars 1200 \
  --enable_summary_predictor \
  --summary_predictor_context_mode structured_ts \
  --summary_predictor_min_confidence high \
  --summary_predictor_min_evidence_strength strong \
  --include_reliability_packet \
  --self_consistency_samples 3 \
  --self_consistency_prompt_style diverse \
  --self_consistency_temperature 0.7 \
  --self_consistency_top_p 0.95 \
  --temperature 0.0 \
  --top_p 1.0 \
  --max_tokens 260 \
  --timeout 180 \
  --retries 4 \
  --retry_backoff 3.0 \
  --sleep 0.2 \
  --thinking_type disabled \
  --write_prompts
```

## 方法对比

本次比较的 test-time LLM routes：

- `initial_llm`：不做二次处理，直接使用 released in-context label。
- `direct_reflection`：让 LLM 反思初始 in-context prediction。
- `conflict_aware_reflection`：把 encoder prediction/probs 和 LLM prediction 同时给 LLM，让它仲裁。
- `source_verifier`：要求 LLM 在 encoder 和 LLM 两个 source 中二选一。
- `conservative_source_verifier`：默认保留 LLM，只有证据很强才切换到 encoder。
- `majority_vote`：encoder、初始 LLM、time-series pattern、text context、reliability audit 多数投票。
- `self_consistency`：3 次多视角生成后取多数。
- `gated_self_consistency`：只在 self-consistency 满足 gate 时切换。
- `summary_llm`：让 LLM 基于 summary/structured_ts 输出 label、confidence、evidence_strength、key evidence。
- `gated_summary_llm`：只在 summary_llm 置信和证据强度满足 gate 时切换。

## 结果

所有 14 个样本都是 encoder/LLM conflict sample。

| method | accuracy | delta vs initial LLM | changed | wrong->right | right->wrong | net |
|---|---:|---:|---:|---:|---:|---:|
| initial_llm | 0.7857 | 0.0000 | 0 | 0 | 0 | 0 |
| encoder | 0.2143 | -0.5714 | 14 | 3 | 11 | -8 |
| direct_reflection | 0.5714 | -0.2143 | 5 | 1 | 4 | -3 |
| conflict_aware_reflection | 0.5714 | -0.2143 | 3 | 0 | 3 | -3 |
| source_verifier | 0.2143 | -0.5714 | 14 | 3 | 11 | -8 |
| conservative_source_verifier | 0.6429 | -0.1429 | 2 | 0 | 2 | -2 |
| majority_vote | 0.4286 | -0.3571 | 5 | 0 | 5 | -5 |
| self_consistency | 0.6429 | -0.1429 | 6 | 2 | 4 | -2 |
| gated_self_consistency | 0.7143 | -0.0714 | 3 | 1 | 2 | -1 |
| summary_llm | 0.5714 | -0.2143 | 5 | 1 | 4 | -3 |
| gated_summary_llm | 0.7143 | -0.0714 | 1 | 0 | 1 | -1 |

Parse errors：

```text
direct_reflection: 0
conflict_aware_reflection: 0
source_verifier: 0
conservative_source_verifier: 0
majority_vote: 0
summary_llm: 0
```

## 关键现象

1. 初始 in-context LLM 在这批 conflict samples 上很强：

```text
initial LLM accuracy = 0.7857
encoder accuracy = 0.2143
```

这说明“encoder/LLM 冲突”不是天然错误区，也不是天然该被修正的区域。在本次样本中，它更像是 encoder 容易错、LLM 更可靠的区域。

2. `source_verifier` 完全失败：

```text
selected_source = encoder for all 14 samples
```

这导致它等价于 encoder，accuracy 只有 `0.2143`。原因可能是 prompt 中 encoder probabilities 过于显眼，LLM 被诱导相信 encoder 的数字置信度，即使 encoder 实际在该切片上很差。

3. 直接反思和多数 vote 都不稳定。

`direct_reflection`、`majority_vote` 和 `summary_llm` 都出现了明显 right-to-wrong。也就是说，让 LLM “再想一下”并不自动提升，尤其当初始 in-context 已经正确时，二次推理容易被额外信号带偏。

4. gated 方法伤害较小，但仍未超过初始 LLM。

`gated_self_consistency` 和 `gated_summary_llm` 是伤害最小的两个二次方法，但仍然比初始 LLM 低 `0.0714`。这说明 gate 的方向是对的，但当前 gate 还不够知道“什么时候不要动”。

## 对 TTA 叙事的影响

这次实验削弱了一个朴素叙事：

```text
encoder 和 LLM 冲突时，让 LLM 仲裁即可提升。
```

更合理的叙事应该变成：

```text
冲突本身不是更新信号；冲突 + 可靠性画像 + 局部历史表现 + 时序证据一致性，才可能构成 TTA 触发信号。
```

也就是说，我们的 TTA 不应该只是：

```text
detect conflict -> ask LLM to choose encoder or LLM
```

而应该是：

```text
detect conflict
  -> estimate source reliability on similar states
  -> ask LLM for structured evidence, not source choice
  -> update/gate only when evidence and reliability both support switching
```

## 下一步建议

短期最该做两件事：

1. 重新定义触发区：

不要只选 `encoder_pred != llm_pred`。应该选：

```text
encoder/LLM conflict
+ initial LLM low reliability
+ retrieval neighborhood ambiguous
+ temporal evidence contradicts initial LLM
```

2. 改 prompt：

不要让 LLM 直接看到完整 encoder probability 并二选一。更好的输入是 compact reliability profile：

```text
encoder profile: historically unreliable in this entropy/confidence bucket
LLM profile: historically reliable/unreliable in similar retrieval geometry
current structured time-series evidence
current summary
```

输出也不要是简单 source choice，而是：

```text
{
  "evidence_state": ...,
  "switch_recommendation": "keep_initial" | "switch" | "abstain",
  "switch_condition": ...,
  "confidence": ...
}
```

当前结果反而让故事更清楚：我们的新 TTA 需要解决的不是“让 LLM 多想”，而是“让 test-time 系统学会什么时候不该改，以及在什么证据组合下才值得改”。
