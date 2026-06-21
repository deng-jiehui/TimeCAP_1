# TimeCAP-Faithful LLM-Side TTA 架构记录

记录日期：2026-06-11

本文档记录这次围绕 TimeCAP in-context prompt 的 API 实验。当前结论是：这条线可以作为一个严谨的 LLM-side TTA baseline 或诊断实验，但暂时不适合作为最终主创新点。它仍然太依赖 TimeCAP 原始的 summary retrieval in-context 框架，故事上还没有真正从 TimeCAP 分离出来。

## 一句话定位

当前方法可以称为：

```text
TimeCAP-faithful retrieval-calibrated in-context TTA
```

它做的事情是：保持 TimeCAP 的 `gpt_summary + encoder embedding retrieval + reference summaries/outcomes + current summary -> LLM label` 主流程不变，只在 test time 改变 retrieval examples 的组织方式，并给 LLM 加入简短的 retrieval calibration note。

更谨慎的论文定位：

```text
An LLM-side in-context TTA diagnostic built on top of the TimeCAP prompt pipeline.
```

不建议直接把它写成我们的最终 proposed method。

## 代码入口

主脚本：

```text
experiments/time_series_multimodal_tta/src/run_timecap_faithful_incontext.py
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_timecap_faithful_incontext/
```

API 配置来自 `.env`：

```text
OPENAI_BASE_URL
OPENAI_MODEL
OPENAI_API_KEY
```

脚本支持 retry/backoff：

```text
--retries
--retry_backoff
--retry_backoff_max
--timeout
--sleep
```

## 数据流

整体流程：

```text
released TimeCAP dataset
        |
        |-- gpt_summary text
        |-- labels
        |-- encoder/embeddings/*.pkl
        |
split reconstruction
        |
for each test sample:
        |
        |-- current encoder embedding
        |-- cosine retrieval from train embeddings
        |-- select k reference summaries/outcomes
        |-- optional retrieval calibration note
        |-- current gpt_summary
        |
OpenAI-compatible API
        |
parse label text
        |
metrics against true label
```

注意：

- `dataset/*/gpt_predict_in-context` released predictions 只作为 reference anchor 读取，不进入 prompt。
- prompt 不读取 test label。
- prompt 不读取 encoder logits/probabilities。
- prompt 当前不包含原始时序数组。
- prompt 当前不做多数 vote。
- prompt 当前不做直接 reflection。
- 脚本不更新 encoder、classifier 或任何模型参数。

## Prompt 组成

每个样本有一个 domain-specific system prompt：

- finance：professional financial forecaster
- weather：professional weather forecaster
- healthcare：professional healthcare forecaster

user prompt 由四部分组成：

```text
task definition
        |
k retrieved training summaries + known outcomes
        |
optional retrieval calibration note
        |
current summary + constrained label response instruction
```

也就是说，LLM 目前真正看到的是：

- 当前样本的 TimeCAP `gpt_summary`
- 训练集中相似样本的 `gpt_summary`
- 这些训练样本的 label/outcome
- 可选的 retrieval neighborhood label counts

它没有看到：

- encoder 概率
- encoder hard prediction
- raw time-series values
- 用户侧额外资料
- released in-context prediction
- test label

## Retrieval/TTA 变体

### nearest

TimeCAP-faithful baseline。直接取 encoder embedding 最近的 top-k training summaries。

```text
--retrieval_mode nearest
```

### nearest + diagnostics

仍然取最近 top-k，但给 LLM 一个简短校准提示，说明最近 `candidate_pool_k` 个训练样本里的标签分布，以及最终选入 prompt 的标签分布。

```text
--retrieval_mode nearest
--include_retrieval_diagnostics
```

关键点：这是 calibration note，不是 hard vote。

### contrastive + diagnostics

保留最近 anchor，同时从其他 label 中找最近 counterexamples，强制 prompt 覆盖更多标签。

```text
--retrieval_mode contrastive
--include_retrieval_diagnostics
```

风险：如果 counterexamples 太远，会给 LLM 引入噪声。

### adaptive_contrastive + diagnostics

默认使用 nearest。只有当局部 retrieval pool 标签分布不确定时，才切换到 contrastive。

触发条件：

```text
(top_pool_count - second_pool_count) / pool_k <= adaptive_margin_threshold
```

当前默认：

```text
candidate_pool_k = 20
adaptive_margin_threshold = 0.4
```

命令：

```text
--retrieval_mode adaptive_contrastive
--include_retrieval_diagnostics
```

这次 70-sample probe 中，实际使用：

```text
nearest: 63
contrastive: 7
```

## 当前小实验结果

实验设置：

```text
datasets = finance_sp500, finance_nikkei, weather_ny, weather_sf, weather_hs,
           healthcare_positive, healthcare_mortality
split = test
limit_per_dataset = 10
total = 70 samples
k = 5
temperature = 0.0
seed = 2026
```

结果：

| method | accuracy | macro-F1 | notes |
|---|---:|---:|---|
| Our API nearest baseline | 0.6714 | 0.4580 | TimeCAP-faithful nearest retrieval |
| TimeCAP released labels on same 70 | 0.6857 | 0.4707 | reference anchor only |
| nearest + diagnostics | 0.7143 | 0.4872 | fixed 3 samples vs nearest, no observed harms |
| contrastive + diagnostics | 0.6857 | 0.4708 | helped some cases, hurt others |
| adaptive contrastive + diagnostics | 0.7286 | 0.4983 | best current variant, net +4 vs nearest |

对应 artifact：

```text
runs_timecap_faithful_incontext/timecap_faithful_ic_7ds_l10_temp0_seed2026/
runs_timecap_faithful_incontext/timecap_nearest_diagnostics_tta_7ds_l10_temp0_seed2026/
runs_timecap_faithful_incontext/timecap_contrastive_retrieval_tta_7ds_l10_temp0_seed2026/
runs_timecap_faithful_incontext/timecap_adaptive_contrastive_tta_7ds_l10_temp0_seed2026/
```

## 这条线的价值

它证明了几件事：

- 用我们自己的 API 按 TimeCAP-faithful prompt 跑，结果和 released in-context anchor 是同一量级。
- LLM 不是只能被动接收 top-k examples；test-time retrieval geometry 的说明会影响 LLM 判断。
- 盲目 contrastive 不稳定，说明 prompt example 的分布不是越平衡越好。
- adaptive contrastive 比固定 contrastive 更合理，因为只在局部邻域模糊时引入反例。
- 这个方向能帮助 LLM prediction，而不是只帮助 encoder logits。

## 为什么故事感还不够

当前问题不是没有效果，而是独立性不够强。

主要原因：

- 核心 pipeline 仍是 TimeCAP：summary、embedding retrieval、reference outcomes、current summary、LLM label。
- 我们的变化主要在 prompt construction 和 retrieval example selection，像是 TimeCAP in-context 的增强项。
- 没有形成新的 test-time adaptation target。encoder 不更新，LLM 也没有被显式要求维护可复用状态、规则或诊断变量。
- 没有把时序多模态的独有结构讲出来。当前 prompt 仍然主要是 text summary 层面的 retrieval calibration。
- 和 TimeXL 一类历史检索/记忆增强方向存在叙事重叠风险。即使机制不同，也容易被理解为“换一种 retrieval prompt augmentation”。
- 70-sample probe 只能说明信号存在，不能支撑强创新声明。

因此，当前方法更适合放在：

```text
LLM-side TTA baseline / diagnostic ablation / stepping stone
```

而不是：

```text
main proposed architecture
```

## 暂时不要这样写

不建议写：

```text
我们提出一种全新的 LLM TTA 框架，通过历史检索增强大模型推理。
```

这个表述太接近已有 retrieval-augmented time-series LLM 工作，也太像 TimeCAP 自带 in-context 流程。

也不建议写：

```text
我们的核心创新是 adaptive contrastive in-context retrieval。
```

因为这更像 prompt/retrieval 层面的局部改造。

## 更好的后续故事方向

后面可以把这次实验保留下来作为证据，但主创新需要从 TimeCAP 分离出来。几个更有故事感的方向：

### 1. LLM as Test-Time Arbiter

让 LLM 不只是预测 label，而是在 encoder 与 in-context prediction 冲突时做仲裁。

输入可以是：

- 当前 summary
- retrieval neighborhood 的标签几何
- encoder/LLM 是否冲突
- 不暴露过细 encoder logits 的 compact uncertainty summary
- 任务相关的少量补充事实

输出可以是：

- final label
- conflict reason
- whether to trust encoder, retrieval memory, or summary reasoning

这个故事比“再做 retrieval”更清楚：LLM 是 test-time decision controller。

### 2. Evidence-State TTA

让 LLM 生成结构化 evidence state，而不是直接输出 label。

例如：

```text
trend_strength
volatility_regime
seasonality/rain-risk cue
recent reversal cue
retrieval agreement cue
missing evidence cue
```

这些 evidence state 同时用于：

- prompt reasoning
- encoder-side lightweight adapter/gate

这样 LLM 帮助 encoder，encoder 的局部几何也帮助 LLM。

### 3. Bidirectional Encoder-LLM TTA

做成闭环：

```text
encoder finds unstable/conflict sample
        |
LLM reads summary + compact diagnostics
        |
LLM emits structured correction/evidence
        |
encoder-side gate/prototype uses that evidence to adapt logits
        |
final prediction
```

这个方向更符合“时序多模态独有特点”：不是单纯用 LLM 读文字，而是让时序 encoder 的几何结构和 LLM 的语义判断互相校准。

### 4. Time-Series Aware Prompt TTA

下一版 prompt 可以纳入原始时序的 compact statistics，而不是直接塞长数组。

例如：

```text
last value change
short/long trend
volatility percentile
recent extrema
periodicity/phase cue
missingness
domain-specific threshold distance
```

这比 raw time-series 更可控，也更容易解释为什么它是 time-series multimodal TTA。

## 后续实验建议

短期先不要急着把 adaptive contrastive 写成主方法。建议下一步做两个分离实验：

1. Larger sanity check：

```bash
/disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/run_timecap_faithful_incontext.py \
  --datasets finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality \
  --limit_per_dataset 50 \
  --retrieval_mode adaptive_contrastive \
  --include_retrieval_diagnostics \
  --run_name timecap_adaptive_contrastive_tta_7ds_l50_temp0_seed2026 \
  --sleep 0.8 --retries 4 --retry_backoff 3.0 --retry_backoff_max 60 --timeout 180
```

2. New story probe：

```text
encoder/in-context conflict samples
        |
LLM arbiter prompt with summary + retrieval diagnostics + compact time-series stats
        |
compare against:
  - encoder only
  - TimeCAP-faithful in-context
  - direct reflection
  - majority vote
  - adaptive contrastive
```

这个实验更能回答我们真正关心的问题：TTA 如何同时帮助 LLM 和 encoder，而不是只在 TimeCAP prompt 上做 retrieval 调整。

第一次 conflict-aware pilot 已记录在 `CONFLICT_AWARE_LLM_TTA_PILOT.md`。结果显示，单纯在 encoder/LLM 冲突样本上做 reflection、source verifier 或 majority vote 不可靠；该切片中初始 in-context LLM 明显强于 encoder，二次仲裁经常过度切换。因此后续应把重点放在 reliability profile、structured evidence-state 和 conservative gate，而不是“冲突即触发修改”。

## 当前结论

这次架构应该被保留，因为它建立了一个可靠的 LLM-side TimeCAP-faithful baseline，也证明 retrieval geometry 可以影响 LLM 推理。

但它暂时不是最有故事感的创新。后续主线应从“怎么选 in-context examples”转向“LLM 如何在 test time 作为多模态冲突仲裁器或 evidence-state generator，反过来帮助 encoder 完成适应”。
