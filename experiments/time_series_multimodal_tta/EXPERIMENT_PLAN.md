# TimeCAP 七数据集多模态 TTA 实验文档

## 必读规则

每次开始实验、改命令、改模型结构、整理结果之前，先读本文件。后续实验以本文件为准；如果实验设定改变，必须先更新本文件，再跑实验。

当前主线只考虑原 TimeCAP released 七个数据集：

- `weather_ny`
- `weather_sf`
- `weather_hs`
- `healthcare_mortality`
- `healthcare_positive`
- `finance_sp500`
- `finance_nikkei`

TDA 和 DPE 都作为 TTA baseline，不参与我们的新融合设计。不要在新方法里使用 TDA cache、TDA logits、TDA retrieval、TDA confidence，也不要把 DPE prototype/logits 当作新方法内部组件。

当前主线先固定 base 架构和 baseline 口径：`MyStructuredModel base`、`TDA baseline`、`LoRA-TTT baseline`、`Noisy TTA / NTTA baseline`、`TTRV baseline`、`DPE baseline`、以及可选最终 `gpt_predict_in-context` 融合。`gpt_predict_in-context` 只作为最后测试阶段的 in-context 预测融合或对比，不影响任何 TTA baseline 的初始化、更新和选择。

TTCA（Test-Time Collaboration Adaptation）是当前主创新候选线，但它不改 encoder、不改 LLM prompt，也不复用 TDA/DPE 内部 cache/prototype。TTCA 的 adaptation target 是 frozen encoder 与 released in-context LLM 之间的 test-time collaboration policy。最新流程见 `TTCA_DIRECTION_DIAGNOSTICS.md`：先用 oracle/LODO 做诊断，再做无标签 target-side sparse adoption，最后推进到两阶段 sparse LLM-call gate。当前主协议候选是 source-calibrated streaming TTCA：先用 source-domain uncertainty 分布校准固定 call threshold，让 target 流逐样本决定是否调用 LLM；再只在 called samples 上用 task-type reliability field（binary/multi-class threshold）和 source precision 决定是否采纳 LLM。正式主协议必须遵守 no-peeking：第 `t` 个 target 样本只能使用 source/val 信息、当前样本无标签信号和 `1..t-1` 的 target 历史前缀，不能预读完整 target test split 的排序、分位数或预测分布。旧 target top-k sparse-call 和当前 full-batch JS cap 都只作为 batch replay diagnostic；不要直接训练 target tune-label supervised router。

## 当前架构

模型名：`MyStructuredModel`。

整体流程：

```text
time-series input
        ↓
daily / patch / phase 时序入口
        ↓
time_series embedding

可选 time-series 派生分支:
frequency embedding

互斥文本模态之一:
summary_text / evidence / event / event_context
        ↓
modality embeddings
        ↓
token_transformer 或 append/gate fusion
        ↓
classification head
        ↓
base logits
        ↓
TTA baseline: TDA cache 或 DPE prototype
        ↓
可选最终 in-context 融合
```

时序侧入口必须区分清楚：

- `daily`：每个时间步一个 token。
- `patch`：滑窗 patch token。只在 `timeseries_tokenizer=patch` 时使用 `patch_len` 和 `patch_stride`。
- `phase`：周期 phase-grouped token。只在 `timeseries_tokenizer=phase` 时使用 `phase_period`。

`patch` 和 `phase` 是两个不同的时序入口，不能再写成同一个 `patch_encoder` 概念。代码里旧字段 `patch_encoder` 只允许作为老 checkpoint / 老命令兼容别名，新实验统一写 `timeseries_tokenizer`。

`frequency` 不是文本模态，也不是 `patch/phase` 的替代。它是从原始时间序列并行计算的频域分支：

```text
raw time series
        ↓
demean over time
        ↓
rFFT magnitude
        ↓
log1p
        ↓
MLP
        ↓
frequency embedding
```

DPE 中 `frequency` 如果启用，归入 time-series side；否则 time-series side 只有 `time_series`。

## 四个互斥文本模态

`evidence`、`event`、`event_context`、`summary_text` 都属于文本/语义侧信息，但它们来源和含义不同。主实验中它们互相排斥：一次主实验只能选择其中一个作为 text-side modality，不能混用，避免重复使用同一类语义信息或造成不可解释的融合增益。

### `summary_text`

含义：TimeCAP 原始 `dataset/*/gpt_summary/*.txt` 的文本摘要，经 embedding 模型预编码成固定向量。

作用：这是七个 TimeCAP 数据集上当前默认、最合理的文本模态。它最接近原 TimeCAP 的文本输入条件，适合做我们的 text-side prototype。

使用条件：

- 必须有 `gpt_summary` 原文。
- 必须先构建 summary embedding bank。
- 训练或评估时启用 `--summary_text_mode append`。

在 DPE 中：

```text
time-series side: time_series (+ frequency)
text side: summary_text
```

当前七数据集主实验优先使用这一项。

### `evidence`

含义：结构化证据表，来自 `record["evidence_state"]`，字段包括 feature、level、trend、support、strength、uncertainty 等。

作用：适合 FNSPID 或确实有结构化 evidence state 的实验。它不是 TimeCAP 七数据集天然存在的输入。

使用条件：

- 数据中必须有真实 `evidence_state`。
- 如果只是 loader 填的 `dummy_evidence_state()`，不能当作有效文本模态。
- 启用 `--evidence_mode structured`。

在七个 TimeCAP 数据集上：

- 默认没有真实 structured evidence。
- 不把 dummy evidence 写进主实验。
- 如需使用，只能作为额外 ablation，并明确说明 evidence 是如何生成的。

### `event`

含义：每日事件 timeline，来自 `record["event_timeline"]` 或由 `event_evidence/news_texts` 构造。它是按时间步排列的事件 token 序列。

作用：适合有真实事件时间线的数据。模型会编码 event type、direction、polarity、horizon、specificity、relevance、confidence、source 和 event_count。

使用条件：

- 数据必须有真实每日事件或新闻事件。
- 启用 `--event_mode timeline`。
- 如果大部分样本都是 `no_event` 或 mask 全 0，不应作为主文本模态。

在七个 TimeCAP 数据集上：

- 默认不把空 event timeline 当有效文本模态。
- 只有在事件构造过程明确、覆盖率足够、且不和 summary/evidence 重复使用时，才作为 ablation。

### `event_context`

含义：外部预计算的一维上下文向量，通常来自 `.npz`，按 `sample_id` 对齐。它不是 timeline token，而是一个 sample-level context feature。

作用：适合作为 deterministic event/context diagnostic feature。例如 finance controlled event features。

使用条件：

- 必须传入有效 `--event_context_path`。
- 启用 `--event_context_mode append`。
- 缺失样本会补零，因此必须报告 coverage。

在七个 TimeCAP 数据集上：

- 不作为默认主文本模态。
- 如果使用，必须说明 `.npz` 的来源、构造规则和覆盖率。
- 不能和 `summary_text` 同时作为主文本模态。

## 文本模态选择规则

主实验默认选择：

```text
text modality = summary_text
```

只有在以下情况下才换成其它文本模态：

- 使用 `evidence`：数据有真实 structured evidence，不是 dummy。
- 使用 `event`：数据有真实 event timeline，且事件 mask 覆盖率足够。
- 使用 `event_context`：有明确、固定、可复现的 `.npz` context features，并报告来源和 coverage。

禁止配置：

```text
summary_text + evidence
summary_text + event
summary_text + event_context
evidence + event
evidence + event_context
event + event_context
summary_text + evidence + event + event_context
```

这些只能作为非常明确的 overlap diagnostic，不能进入主表。

## TTA Baseline 规则

当前 TTA baseline 包括：

```text
TDA baseline = training-free historical cache adaptation
LoRA-TTT baseline = low-rank episodic test-time training
Noisy TTA / NTTA baseline = noisy detector-based test-time adaptation
TTRV baseline = test-time reinforcement learning with rollout rewards
DPE baseline = dual prototype evolving
    --method dpe        = 旧版 TimeCAP EMA 迁移 baseline
    --method dpe_strict = 更贴近 DPE 论文机制的 TimeCAP-adapted baseline
```

这些 baseline 都只作为对照方法。新融合方法不能直接复用它们的内部 cache/prototype/LoRA 权重/logits/confidence 作为组件。

## TDA Baseline 规则

TDA 的目标是用历史样本 cache 在测试时修正 fixed base logits。它不更新模型参数。

TDA 的基本流程：

```text
train/cache split outputs
        ↓
cache embeddings + cache labels
        ↓
test sample embedding
        ↓
top-k similarity retrieval
        ↓
cache label distribution / cache logits
        ↓
base logits + alpha * cache logits
        ↓
TDA logits
```

TDA 的 tune/validation 只用于选择超参，不能读取 eval/test label 选择配置。TDA 可调参数包括：

- `k`
- `alpha`
- `temperature`
- `confidence_threshold`
- `cache_logit_mode`
- `cache_similarity_mode`
- `prior_tau`

TDA 不读取、不使用：

- DPE prototype
- DPE logits
- online LLM response
- eval labels

## LoRA-TTT Baseline 规则

LoRA-TTT 只作为 baseline，不作为我们的新融合方法组件。当前实现口径是：

```text
--method lora_ttt
    LoRA-TTT-paper-adapted TimeCAP baseline
```

原 LoRA-TTT 中：

```text
image encoder
        -> 后部 Transformer 层 q/k/v/o LoRA
        -> test-time unlabeled objective
        -> 当前 test sample prediction
```

TimeCAP 中对应为：

```text
MyStructuredModel.price_encoder
        -> 后部 Transformer 层 self-attention q/k/v/o LoRA
        -> 64 个时间序列增强视图中按低熵选 top 10%
        -> MEM marginal entropy / pooled masked time-series reconstruction / combined objective
        -> 当前 TimeCAP sample prediction
```

LoRA-TTT 不读取、不使用：

- TDA cache
- TDA logits
- DPE prototype
- DPE logits
- `gpt_predict_in-context`
- eval/test label

LoRA-TTT 不更新：

- base checkpoint 权重
- summary_text/text-side branch
- event/evidence/event_context branch
- classification head

每个 episode 会从固定 checkpoint 拷贝模型并注入 LoRA，只训练 LoRA 参数，预测后丢弃 LoRA copy。`--lora_ttt_episode sample` 最接近论文 per-sample episodic 口径；`batch` 只作为更快的 smoke/grid 口径。

可调参数包括：

- `lora_ttt_steps`
- `lora_ttt_lr`
- `lora_ttt_rank`
- `lora_ttt_alpha`
- `lora_ttt_last_layers`
- `lora_ttt_scope`
- `lora_ttt_target_modules`
- `lora_ttt_loss`
- `lora_ttt_mask_ratio`
- `lora_ttt_num_views`
- `lora_ttt_confident_fraction`
- `lora_ttt_reconstruction_target`

默认更新口径按 LoRA-TTT 论文主设置靠拢：

```text
steps = 1
lr = 0.001
weight_decay = 0.2
rank = 16
lora_alpha = 12
target_modules = q,k,v,o
num_views = 64
confident_fraction = 0.1
mask_ratio = 0.5
mem_weight = 1
reconstruction_weight = 16
reconstruction_target = pooled
```

默认 `lora_ttt_scope=price_encoder`，只更新 `price_encoder` 后部 attention 的 LoRA；`lora_ttt_scope=all_attention` 是额外激进对照，会更新当前架构中所有 active Transformer attention encoder 的 LoRA。phase + token_transformer checkpoint 上，all-attention 对照实际覆盖 `price_encoder.layers.0.self_attn` 和 `modality_token_encoder.layers.0.self_attn`。

不能完全等价于原 LoRA-TTT 论文，因为七个 TimeCAP 数据集没有 CLIP/VLM 图像输入、zero-shot image-text 分类和原始图像 MAE decoder。实验记录必须写成：

```text
LoRA-TTT-paper-adapted TimeCAP baseline
```

不能写成：

```text
original LoRA-TTT reproduction
```

## Noisy TTA / NTTA Baseline 规则

Noisy TTA / NTTA 只作为 baseline，不作为我们的新融合方法组件。当前实现口径是：

```text
--method noisy_tta
    NTTA-paper-adapted TimeCAP baseline
```

原 NTTA 中：

```text
CLIP image feature
        -> AdaND ID/OOD detector

CLIP logits confidence
        -> base unseen mask

Gaussian noisy image samples
        -> synthetic OOD samples
```

TimeCAP 中对应为：

```text
MyStructuredModel fused embedding
        -> TimeCAPOODDetector = Linear(feature_dim, 2)

MyStructuredModel base logits confidence
        -> base_ood_score = 1 - max(softmax(base_logits))

time-series Gaussian noisy views
        -> synthetic OOD samples
```

detector 标签定义固定为：

```text
ID = 1
OOD / noisy = 0
```

base model 全冻结，只更新 detector。detector 的 original sample pseudo label 来自 base OOD mask；noisy view label 固定为 OOD。真实 eval/test label 只用于最终 metrics，不能用于 detector 更新、阈值选择或参数选择。

NTTA 不读取、不使用：

- TDA cache
- TDA logits
- DPE prototype
- DPE logits
- LoRA 权重
- `gpt_predict_in-context`
- eval/test label

NTTA 不更新：

- base checkpoint 权重
- time-series encoder
- summary_text/text-side branch
- event/evidence/event_context branch
- classification head

默认输出口径是最保守的 detector/gate 诊断：

```text
ntta_fusion = none
final_logits = base_logits
```

因此默认分类指标应该与 base 相同，主要报告：

- `ood_rate`
- `detector_id_rate`
- `threshold`
- `mean_detector_ood_score`
- `detector_update_count`
- `synthetic_noisy_count`

如果要让 NTTA 影响分类指标，只能作为明确 ablation：

```text
ntta_fusion = confidence_smoothing
```

它只在 detector 判为 OOD 的样本上把 base probability 向 train class prior 平滑。

可调参数包括：

- `ntta_feature_source`
- `ntta_threshold_type`
- `ntta_fixed_threshold`
- `ntta_queue_length`
- `ntta_warmup_queue_steps`
- `ntta_detector_lr`
- `ntta_noise_std`
- `ntta_num_noisy_views`
- `ntta_fusion`
- `ntta_smoothing_strength`

默认设置：

```text
feature_source = fused
threshold_type = adaptive
fixed_threshold = 0.5
queue_length = 512
warmup_queue_steps = 1
detector_lr = 0.001
noise_std = 0.5,1.0
num_noisy_views = 1
fusion = none,confidence_smoothing
```

不能完全等价于原 NTTA 论文，因为七个 TimeCAP 数据集没有 CLIP/VLM 图像输入、zero-shot image-text 分类和图像 Gaussian noisy view。实验记录必须写成：

```text
NTTA-paper-adapted TimeCAP baseline
```

不能写成：

```text
original NTTA reproduction
```

## TTRV Baseline 规则

TTRV 只作为 baseline，不作为我们的新融合方法组件。当前实现口径是：

```text
--method ttrv
    TTRV-paper-adapted TimeCAP baseline
```

原 TTRV 中：

```text
VLM input
        -> multiple test-time responses
        -> output-frequency reward
        -> low empirical entropy reward
        -> GRPO update
```

TimeCAP 中对应为：

```text
MyStructuredModel base logits + fused embedding
        -> lightweight class-policy adapter
        -> multiple sampled class rollouts
        -> class frequency reward
        -> -entropy(empirical class distribution)
        -> clipped GRPO/PPO-style update
        -> adapted class logits
```

base model 全冻结，只更新 adapter。真实 eval/test label 只用于最终 metrics，不能用于 reward、advantage、policy update 或参数选择。

TTRV 不读取、不使用：

- TDA cache
- TDA logits
- DPE prototype
- DPE logits
- LoRA 权重
- NTTA detector
- `gpt_predict_in-context`
- eval/test label

TTRV 不更新：

- base checkpoint 权重
- time-series encoder
- summary_text/text-side branch
- event/evidence/event_context branch
- classification head

可调参数包括：

- `ttrv_adapter`
- `ttrv_steps`
- `ttrv_lr`
- `ttrv_num_rollouts`
- `ttrv_sample_temperature`
- `ttrv_reward_alpha`
- `ttrv_kl_beta`
- `ttrv_clip_eps`
- `ttrv_advantage_scope`

默认设置：

```text
adapter = linear
steps = 1
lr = 0.001
num_rollouts = 8
sample_temperature = 1.0
reward_alpha = 0.0,0.5,1.0
kl_beta = 0.01
clip_eps = 0.2
advantage_scope = batch
```

不能完全等价于原 TTRV 论文，因为七个 TimeCAP 数据集没有 VLM 生成式 response、VQA prompt、object recognition prompt 和原始语言生成 policy。实验记录必须写成：

```text
TTRV-paper-adapted TimeCAP baseline
```

不能写成：

```text
original TTRV reproduction
```

## DPE Baseline 规则

DPE 只作为 baseline，不作为我们的新方法组件。当前保留两个口径：

```text
--method dpe
    旧版 TimeCAP EMA 迁移 baseline

--method dpe_strict
    更严格贴近 DPE 论文机制的 TimeCAP-adapted baseline
```

`--method dpe` 的目标是维护类别级 EMA prototype，并在测试流中在线更新。当前迁移到 TimeCAP 时作为 baseline 使用两侧 prototype：

```text
time-series prototype:
    time_series
    + optional frequency

text prototype:
    exactly one of summary_text / evidence / event / event_context
```

如果 text modality 不存在或不可用，就不是 Dual Prototype，只能叫 single time-series prototype。实验记录必须明确写出：

```text
DPE mode = dual prototype
```

或：

```text
DPE mode = single time-series prototype
reason = selected text modality unavailable / disabled
```

DPE 不读取、不使用：

- `gpt_predict_in-context`
- TDA cache
- TDA logits
- TDA retrieval
- TDA confidence
- eval labels

DPE 可调参数包括：

- `dpe_alpha`
- `dpe_temperature`
- `dpe_momentum`
- `dpe_confidence_threshold`
- `dpe_time_series_weight`
- `dpe_evidence_weight`

这里的 `dpe_evidence_weight` 是历史命名，含义应理解为 text-side prototype weight，不等于一定使用 `evidence` 模态。后续代码若有机会应改名为 `dpe_text_weight`。

`--method dpe_strict` 尽量贴近 DPE 论文，但仍是 TimeCAP 数据形态下的 adapted baseline。它的对应关系是：

```text
DPE paper textual prototypes
        -> summary_text 类均值初始化的 text prototypes

DPE paper visual prototypes
        -> time_series per-class priority queue prototypes

DPE paper image feature f_v
        -> 当前样本 time_series embedding
```

`dpe_strict` 的在线更新规则：

- text prototype 使用论文式 cumulative average，而不是 EMA。
- time-series prototype 使用每类 priority queue，按 base 预测的 normalized entropy 保留低熵样本。
- 推理用当前 `time_series` embedding 同时匹配 text prototype 和 time-series queue prototype。
- 可选 residual optimization 只更新当前样本的 prototype residual，不更新 MyStructuredModel 参数。
- 不使用 TDA，也不使用 `gpt_predict_in-context`。

`dpe_strict` 不能完全等价于原 DPE 论文，因为七个 TimeCAP 数据集没有 CLIP 图像输入、图像增强、CLIP class prompt template ensemble。实验记录必须写成：

```text
DPE-strict = DPE-paper-adapted TimeCAP baseline
```

不能写成：

```text
original DPE reproduction
```

DPE baseline 的结果必须和 base、TDA baseline 分开报告；不能写成我们的新融合方法。

## In-Context 使用规则

TimeCAP 原始路线可以把 encoder embedding retrieval 和 released `gpt_predict_in-context` 融合。因此实验表里要保留：

```text
TimeCAP
TimeCAP + in-context
MyStructuredModel base
MyStructuredModel + TDA baseline
MyStructuredModel + LoRA-TTT baseline
MyStructuredModel + Noisy TTA / NTTA baseline
MyStructuredModel + TTRV baseline
MyStructuredModel + DPE baseline
MyStructuredModel + DPE-strict baseline
MyStructuredModel + TDA baseline + in-context
MyStructuredModel + DPE baseline + in-context
MyStructuredModel + DPE-strict baseline + in-context
```

但必须注意：

- in-context 是最后测试阶段的预测融合或对比。
- in-context 不参与 TDA cache 构建或 TDA 参数选择。
- in-context 不参与 DPE prototype 初始化。
- in-context 不参与 DPE prototype 更新。
- in-context 不参与 DPE 参数选择。
- 不再单独报告 `IC only F1` 作为主列，除非放到附录或诊断表。

主表推荐列：

```text
dataset
method
timeseries_tokenizer
frequency_mode
text_modality
DPE mode
TDA mode
F1 macro
AUROC
Accuracy
```

## 当前推荐主实验矩阵

第一组：确认 TimeCAP baseline。

```text
TimeCAP encoder
TimeCAP encoder + released gpt_predict_in-context
```

第二组：我们的 base。

```text
MyStructuredModel
timeseries_tokenizer = daily / patch / phase
text_modality = summary_text
fusion_mode = token_transformer
frequency_mode = none 或 append
```

第三组：TTA baseline。

```text
MyStructuredModel + TDA baseline
cache side = train/cache split embeddings + labels

MyStructuredModel + LoRA-TTT baseline
trainable side = time_series encoder LoRA only
loss = MEM / masked token reconstruction / combined

MyStructuredModel + Noisy TTA / NTTA baseline
trainable side = linear ID/OOD detector only
synthetic OOD = Gaussian noisy time-series views

MyStructuredModel + TTRV baseline
trainable side = lightweight class-policy adapter only
reward = rollout class frequency + low empirical entropy

MyStructuredModel + DPE baseline
time-series side = time_series (+ optional frequency)
text side = summary_text

MyStructuredModel + DPE-strict baseline
query side = time_series (+ optional frequency)
text prototype source = summary_text
time queue source = time_series (+ optional frequency)
```

第四组：最后融合 in-context。

```text
MyStructuredModel + TDA baseline + released gpt_predict_in-context
MyStructuredModel + DPE baseline + released gpt_predict_in-context
MyStructuredModel + DPE-strict baseline + released gpt_predict_in-context
```

第五组：TTCA 主创新候选。

```text
frozen MyStructuredModel static-base encoder expert
frozen released TimeCAP in-context LLM expert
target-side sparse LLM-call/adoption collaboration gate
```

TTCA 第五组与第四组不同：第四组是固定 final fusion / baseline 对比；第五组只适应测试时协作策略，报告 call budget、switch/adoption budget 和 risk-coverage。默认先跑 `encoder_default` 和 `domain_prior_default` 两个可部署版本，不用 target test label 选择 default expert、threshold 或 budget。报告时必须区分：

```text
sparse adoption diagnostic = released LLM prediction 已经可见后决定是否采纳
sparse call diagnostic = 先决定是否调用 LLM，再决定是否采纳
```

当前 sparse-call 主协议候选：

```text
call gate = source-calibrated fixed threshold on encoder uncertainty
nominal call budgets = 30% / 50%, report realized target call rate
adoption gate = task-type source precision threshold
binary threshold = 0.50
multi-class threshold = 0.55
```

其中 task type 只来自 label-space 维度，不读 target label。`0.50` 是二分类 conflict 的盈亏平衡点；`0.45` 只作为 smoothing/robustness point。名义 `30%` 和 `50%` 预算都要报告 realized call rate；`100%` call 只作为 always-call/replay ablation，不作为主方法。当前 artifact 在：

```text
experiments/time_series_multimodal_tta/artifacts/ttca_streaming_source_threshold/
```

## 推荐优先级

优先跑：

1. `timeseries_tokenizer=daily`, `summary_text`, `frequency_mode=none`
2. `timeseries_tokenizer=patch`, `summary_text`, `frequency_mode=none`
3. `timeseries_tokenizer=phase`, `summary_text`, `frequency_mode=none`
4. 最好的时序入口 + `frequency_mode=append`
5. 最好的 base + TDA baseline
6. 最好的 base + LoRA-TTT baseline
7. 最好的 base + Noisy TTA / NTTA baseline
8. 最好的 base + TTRV baseline
9. 最好的 base + DPE baseline
10. 最好的 base + DPE-strict baseline
11. TDA/DPE/DPE-strict baseline + in-context final fusion
12. TTCA oracle diagnostic：确认 frozen experts 的 collaboration upper bound
13. TTCA LODO diagnostic：只作为 source/domain prior 和 feature sanity check
14. 先运行 `build_strict_chrono_protocol.py`，生成 original-test-preserved manifest：原始 `test` 保留为 `final_test`，只把原始 `train/val` 重划为 `train/calib/dev`
15. 检查 `strict_split_audit.md`：`train/calib/dev/final_test` 无 overlap，且 `final_test` 不参与 calibration、selection 或 call-gate tuning
16. 对 `calib/dev` 生成 LLM predictions；prediction rows 只能写 `llm_pred/pred/prediction/class_id`，不能写 `y_true/label/label_id`
17. 运行 `run_ttca_strict_dev_tune.py`，只用 `calib/dev` 锁定每个预注册 budget 的 TTCA 超参数
18. 对 `final_test` 按 locked call gate 生成 called-only LLM predictions；100% budget 是预注册 always-call 例外，但仍不能看 final labels
19. 运行 `run_ttca_locked_final.py`，只读取 `locked_hparams.json` 和 final LLM predictions，拒绝任何调参参数
20. TTCA ablation：`called conflict adopt` 与纯 uncertainty adoption 只在 strict final 主表之外报告；full-batch JS distribution guard、stream_js_guard、target top-k 都只能作为离线 label-collapse 诊断
21. TTCA shared-memory / causal distribution-guard ablation：只在 streaming sparse-call gate 跑通后加入，且只能读当前样本之前的 target 前缀，优先处理 weather_sf 高调用率退化

不要一开始就混入 `evidence/event/event_context`。它们和 `summary_text` 是互斥文本模态，必须单独做清楚。

## 结果记录要求

每次实验必须记录：

- 日期
- git diff 或至少修改文件列表
- dataset
- run_dir
- checkpoint
- `timeseries_tokenizer`
- `frequency_mode`
- `text_modality`
- `fusion_mode`
- 是否使用 TDA baseline
- TDA 参数
- 是否使用 LoRA-TTT baseline
- LoRA-TTT 参数
- 是否使用 Noisy TTA / NTTA baseline
- NTTA 参数
- 是否使用 TTRV baseline
- TTRV 参数
- 是否使用 DPE
- DPE 口径：`dpe` 还是 `dpe_strict`
- DPE 参数
- 是否使用 in-context final fusion
- 是否使用 TTCA collaboration gate
- TTCA default expert：`encoder_default` / `domain_prior_default` / 其它
- TTCA 协议类型：`sparse_adoption` / `sparse_call`
- TTCA call budget、actual call rate、called-conflict rate
- TTCA switch/adoption threshold 和 switch rate
- TTCA 是否使用 shared memory
- TTCA 是否使用 distribution guard / JS drift cap；若使用完整 target test split 分布，必须标为 batch replay diagnostic，不能进正式主表
- TTCA 是否读取 target label 做 router 训练或选择，正式方法必须为 no
- TTCA 是否使用 source test labels 做 calibration；若为 yes，必须写明是 released LLM coverage 限制下的 diagnostic 妥协
- TTCA call gate 是否 target-transductive；正式 streaming 主协议必须为 no
- TTCA guard 是否预读未来 target 样本或完整 target 分布；正式 streaming 主协议必须为 no
- F1 macro
- AUROC
- Accuracy
- 是否 dual prototype；如果不是，写清楚为什么

如果发现某个数据集上 DPE 退化成 single time-series prototype，优先检查：

1. 是否没有开启任何文本模态。
2. 是否 summary embedding bank 没加载。
3. `summary_text_mode` 是否不是 `append`。
4. 对应 `sample_id` 是否没有 summary embedding。
5. `raw_segments` 里是否没有 `summary_text` label。

## 写作边界

论文叙事中保持这些边界：

- TDA 是 baseline，不是我们融合方法的一部分。
- DPE 是 baseline，不是我们融合方法的一部分。
- Noisy TTA / NTTA 是 baseline，不是我们融合方法的一部分；只能写作 `NTTA-paper-adapted TimeCAP baseline`。
- TTRV 是 baseline，不是我们融合方法的一部分；只能写作 `TTRV-paper-adapted TimeCAP baseline`。
- `gpt_summary` 是固定文本输入，不是在线 LLM。
- `gpt_predict_in-context` 是最后测试时融合或对比，不是训练，也不是 DPE。
- `summary_text/evidence/event/event_context` 是互斥文本模态，不是可以随便堆叠的四个 branch。
- TTCA 的创新点是测试时协作策略，不是 prompt engineering、encoder-side TTA、TDA cache 或 DPE prototype。
- TTCA oracle 只能作为上界动机；target test label 不能用于可部署 router 的训练、阈值选择、default expert 选择或 budget 选择。
- TTCA 主方法也不能预读完整 target test split 的无标签预测分布；full-batch JS cap、target-wide quantile 和 target top-k 都只能作为 replay diagnostic。
- TTCA sparse adoption 与 sparse call 必须分开写；只有 sparse call 才能支撑 “LLM is an on-demand test-time consultant” 的成本叙事。
- TTCA 当前主协议不是 supervised router，而是 `source-threshold uncertainty call gate + task-type reliability field + source precision adoption`；task type 来自 label-space 维度，不读 target label。
- 旧 `topk` sparse-call 是 transductive replay diagnostic，不能写成可部署 test-time policy。

当前最干净的主线：

```text
TimeCAP 七数据集
        ↓
MyStructuredModel
        ↓
time-series tokenizer: daily / patch / phase
        ↓
text modality: gpt_summary embedding
        ↓
token_transformer fusion
        ↓
TTA baseline: TDA cache / DPE dual prototype
        ↓
optional final in-context fusion
```
