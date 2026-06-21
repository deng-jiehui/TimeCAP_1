# 当前架构与 TTA Baseline 说明

本文档说明当前七个 TimeCAP released 数据集实验中，`MyStructuredModel` 如何从输入得到分类结果，以及 TDA、LoRA-TTT、Noisy TTA/NTTA、TTRV、DPE、BATCLIP、VQ-TTT、SDA、in-context 这些 test-time 部分如何得到最终指标。每次改实验或解释结果前，先读 `EXPERIMENT_PLAN.md`，再读本文档。

LLM-side TimeCAP-faithful in-context API 实验单独记录在 `TIMECAP_FAITHFUL_LLM_TTA_ARCHITECTURE.md`。那条线当前定位为 baseline/diagnostic：它验证 retrieval-calibrated prompt construction 能影响 LLM 推理，但暂时不作为最终主创新点。

TTCA（Test-Time Collaboration Adaptation）主创新方向的 oracle / LODO router 诊断实验记录在 `TTCA_DIRECTION_DIAGNOSTICS.md`。这些诊断 run 不进正式 `*_static_evctx_base.json` 结果表。

## 口径

当前实验对象是七个 TimeCAP released 数据集：

- `weather_ny`
- `weather_sf`
- `weather_hs`
- `healthcare_mortality`
- `healthcare_positive`
- `finance_sp500`
- `finance_nikkei`

当前方法边界：

- `MyStructuredModel base` 是我们的固定 encoder/classifier 架构。
- 正式 `BaseF1` 口径统一为 `MyStructuredModel + static evidence-context adapter`：adapter 只用 train labels 拟合，gate 只在 val/tune split 选择；不读 test label，不做 test-time update。
- 正式 `BaseF1` 不包含 TDA、DPE、LoRA-TTT、Noisy TTA/NTTA、TTRV、TPT、BATCLIP、VQ-TTT、SDA 或 released in-context fusion。
- `TDA` 是 TTA baseline，不是新融合方法的一部分。
- `LoRA-TTT` 是 TTT baseline，不是新融合方法的一部分。
- `Noisy TTA / NTTA` 是 TTA baseline，不是新融合方法的一部分。
- `TTRV` 是 test-time RL baseline，不是新融合方法的一部分。
- `DPE` 是 TTA baseline，不是新融合方法的一部分。
- `BATCLIP`、`VQ-TTT`、`SDA` 都是 `TimeCAP-adapted baseline`，不是原论文完整复现。
- `gpt_predict_in-context` 是最后测试阶段的 released prediction fusion，不参与训练，也不参与 TDA/LoRA-TTT/NTTA/TTRV/DPE 的初始化、更新或参数选择。
- `summary_text/evidence/event/event_context` 是互斥文本模态；七数据集主实验默认只用 `summary_text`。

## Base 架构如何得到结果

当前 base 主线是：

```text
time-series input
        ↓
daily / patch / phase tokenizer
        ↓
time_series vector

summary_text embedding
        ↓
summary_text vector

modality vectors
        ↓
token_transformer fusion
        ↓
classification head
        ↓
base logits
        ↓
softmax / argmax
        ↓
base prediction
```

### 时间序列入口

时间序列入口有三个，互相不同：

- `daily`：每个时间步一个 token，Transformer 后取最后一个 token 作为 `time_series` vector。
- `patch`：用滑窗把时间序列切成 patch token，Transformer 后对 token 求平均。
- `phase`：按周期 phase 把时间序列重排成 phase-grouped token，Transformer 后对 token 求平均。

注意：`patch` 和 `phase` 是两个不同入口，不能混成一个 `patch_encoder` 概念。旧字段 `patch_encoder` 只作为兼容别名。

### 文本侧输入

七数据集主实验使用 `summary_text`：

```text
dataset/*/gpt_summary/*.txt
        ↓
预编码 embedding bank
        ↓
LayerNorm + MLP projection
        ↓
summary_text vector
```

这个过程不在线调用 LLM。`gpt_summary` 原文已经存在，embedding bank 是固定输入。

### token_transformer 融合

当前主实验使用 `fusion_mode=token_transformer`。模型先把每个模态变成同维度 vector，例如：

```text
time_series
summary_text
optional frequency
optional evidence / event / event_context
```

然后给每个模态加 modality type embedding，再在前面加一个 `cls` token：

```text
[cls, time_series, summary_text, ...]
        ↓
small Transformer
        ↓
cls output
        ↓
fused embedding
```

最后分类头是一个 MLP：

```text
LayerNorm
Linear
GELU
Dropout
Linear(num_classes)
        ↓
base logits
```

base 指标由 `base logits` 直接得到：

```text
prob = softmax(base logits)
pred = argmax(prob)
F1 macro / Accuracy / AUROC
```

注意：上面是原始架构输出。所有 TTA/TTT baseline 的正式对比表使用统一 `BaseF1 = MyStructuredModel + static evidence-context adapter`。这个 adapter 是静态 no-TTA base stage，不是 TTA 方法本身；它只用 train split 标签拟合证据上下文专家，并用 tune split 选择固定 gate，然后在所有 baseline 开始前生成统一 base logits。若需要原始架构消融，显式使用 `--static_base_stage raw_model`。

## TTA 总体位置

TDA/DPE/NTTA/BATCLIP/VQ-TTT/SDA 这类 logit/prototype/gate/synthetic-domain baseline 发生在 base logits 之后：

```text
base logits
        ↓
TTA baseline
        ↓
adapted logits
        ↓
optional released in-context final fusion
        ↓
final logits / final probability
        ↓
metrics
```

TTA 不重新训练 base encoder，不改训练集，不读取 eval/test label 来更新模型。验证集只用于选择 baseline 超参。

LoRA-TTT 是例外：它是 gradient-based test-time training baseline，会在测试 episode 内临时更新低秩 LoRA 参数，但不会更新、保存或污染 base checkpoint。每个 episode 结束后 LoRA 参数丢弃，下一 episode 从原始 checkpoint 重新开始。

Noisy TTA / NTTA 也是例外：它会在测试流中训练一个额外的线性 ID/OOD detector，但 base encoder、classification head 和所有 TimeCAP 原模型参数保持冻结。detector 的训练信号来自 base logits pseudo mask 和 Gaussian noisy time-series view，不读取真实 eval/test label。

TTRV 也是例外：它会在测试流中训练一个额外的轻量 class-policy adapter，但 base encoder、classification head 和所有 TimeCAP 原模型参数保持冻结。adapter 的训练信号来自同一样本多次 rollout 的输出频率奖励和低 empirical entropy 奖励，不读取真实 eval/test label。

## TDA Baseline

TDA 是 training-free historical cache adaptation。它用历史样本的 embedding 和 label 构建 cache，在测试时用相似样本的标签分布修正当前样本 logits。

### TDA 输入

TDA 使用：

- base 模型输出的 `embeddings`
- base 模型输出的 `logits`
- cache split 的 labels
- cache split 的 modality segments 或 fused embedding

TDA 不使用：

- DPE prototype
- DPE logits
- released in-context prediction 来选 TDA 参数
- eval/test label 来更新或选择配置

### TDA cache 构建

先在允许的 cache split 上跑固定模型，收集：

```text
cache_embeddings
cache_labels
cache_raw_segments
cache_trend_signature
```

cache 默认来自非 eval/test 的 split。若 tune split 也在 cache 中，代码会在 tune 评估时排除 self-match。

### TDA logits 计算

对每个 query sample：

```text
query embedding
        ↓
和 cache embeddings 计算 similarity
        ↓
取 top-k neighbors
        ↓
neighbor labels → one-hot
        ↓
按 similarity/temperature 做 softmax 权重
        ↓
加权得到 cache label distribution
        ↓
转成 cache logits
```

`cache_logit_mode` 决定 cache label distribution 如何变成修正项：

- `probs`：直接用概率分布。
- `log_probs`：用 log probability。
- `prior_probs`：减去 cache class prior。
- `prior_log_probs`：log probability 减 log prior。

### TDA 更新公式

核心形式是：

```text
tda_logits = base_logits + alpha * cache_logits * gate
```

其中：

- `alpha` 控制 cache 修正强度。
- `gate` 由 `confidence_threshold` 或 adaptive 规则决定。
- `temperature` 控制 top-k neighbor 权重尖锐程度。
- `prior_tau` 可对 class prior 做 logit calibration。

如果 `alpha=0`，TDA baseline 等于 base。

### TDA 参数选择

TDA 在 tune/validation split 上扫超参：

```text
k
alpha
temperature
confidence_threshold
cache_logit_mode
cache_similarity_mode
prior_tau
```

选择规则通常按 `selection_metric=f1_macro`。选出的 `best_tune` 再固定用于 test split。最终报告：

```text
eval_base
eval_best
eval_delta = eval_best - eval_base
```

如果接 released in-context，则先得到 TDA logits，再做最后一步 in-context fusion。

## DPE Baseline

DPE 是 dual prototype evolving baseline。当前正式入口只保留严谨复现口径：

```text
--method dpe_strict
    更贴近 DPE 论文机制的 TimeCAP-adapted baseline
```

它只是 baseline，不进入我们的新融合方法。

## LoRA-TTT Baseline

`--method lora_ttt` 复现 LoRA-TTT 的关键机制，并迁移到 TimeCAP 架构。它不是原始 VLM/CLIP 设定的完整复现，而是：

```text
LoRA-TTT-paper-adapted TimeCAP baseline
```

### 与原 LoRA-TTT 的对应关系

原 LoRA-TTT 面向 vision-language model，在 test time 只给 image encoder 后部 Transformer 层加 LoRA，并用无标签目标更新 LoRA 参数。

TimeCAP 中的对应关系是：

```text
LoRA-TTT paper image encoder
        -> MyStructuredModel.price_encoder

LoRA on q/k/v/o of last Transformer layers
        -> price_encoder 后部层 self-attention 的 q/k/v/o 低秩增量

MEM objective
        -> 64 个时间序列增强视图中按低熵选 top 10%，再做 marginal entropy minimization

masked reconstruction / MAE-style objective
        -> 选中视图上 MSE(encode_price(X), encode_price(mask(X))) 的 pooled time-series 表征重建
```

LoRA-TTT 不更新：

- `summary_text` projection 或文本侧输入。
- `evidence/event/event_context` branch。
- classification head。
- base time-series encoder 原权重。
- TDA cache、DPE prototype、released in-context prediction。

### Episodic 更新

默认实现是 episodic：

```text
load fixed base checkpoint
        ↓
copy model for current episode
        ↓
inject LoRA into price_encoder last layers
        ↓
optimize LoRA only with unlabeled objective
        ↓
predict current episode
        ↓
discard LoRA copy
```

`--lora_ttt_episode sample` 最接近论文的 per-sample episodic 口径；`batch` 是更快的 smoke/grid 口径。两者都不读取真实 label 来更新。

### 可调参数

```text
lora_ttt_steps
lora_ttt_lr
lora_ttt_rank
lora_ttt_alpha
lora_ttt_last_layers
lora_ttt_scope = price_encoder / all_attention
lora_ttt_target_modules = q,k,v,o
lora_ttt_loss = mem / reconstruction / combined
lora_ttt_mask_ratio
lora_ttt_num_views
lora_ttt_confident_fraction
lora_ttt_reconstruction_target = pooled / token
```

默认值按论文主设置靠拢：

```text
rank = 16
target_modules = q,k,v,o
last_layers = 2
steps = 1
lr = 0.001
weight_decay = 0.2
lora_alpha = 12
num_views = 64
confident_fraction = 0.1
mask_ratio = 0.5
mem_weight = 1
reconstruction_weight = 16
reconstruction_target = pooled
loss = mem / reconstruction / combined grid
```

如果当前 base 只有 1 个 `price_encoder` layer，`last_layers=2` 会自动退化为实际存在的最后 1 层。

`lora_ttt_scope=price_encoder` 是默认 paper-adapted baseline，只给 `price_encoder` 后部 attention 加 LoRA。`lora_ttt_scope=all_attention` 是额外激进对照，会给当前架构中所有 active Transformer attention encoder 加 LoRA；在 phase + token_transformer checkpoint 上，实际更新的是：

```text
price_encoder.layers.0.self_attn
modality_token_encoder.layers.0.self_attn
```

这个对照仍然只训练 LoRA 低秩参数，不更新 base 权重、classification head 或非 attention projection/MLP 参数。

### 结果报告

LoRA-TTT 和 TDA/DPE 一样必须单独报告：

```text
eval_base
eval_best
eval_delta
tune_grid
```

不能写成：

```text
original LoRA-TTT reproduction
```

因为 TimeCAP 七数据集没有原论文的图像输入、CLIP zero-shot image-text 分类、图像增强和原始 MAE decoder。

## Noisy TTA / NTTA Baseline

`--method noisy_tta` 复现 Noisy Test-Time Adaptation in Vision-Language Models 的核心机制，并迁移到 TimeCAP 架构。它不是原始 CLIP/VLM 设定的完整复现，而是：

```text
NTTA-paper-adapted TimeCAP baseline
```

### 与原 NTTA 的对应关系

原 NTTA 面向 CLIP/VLM，用 CLIP logits confidence 得到 base unseen mask，再训练一个 AdaND detector 区分 ID/OOD。Gaussian noisy image feature 作为 synthetic OOD。

TimeCAP 中对应为：

```text
CLIP image feature
        -> MyStructuredModel fused embedding

CLIP logits confidence
        -> MyStructuredModel base logits softmax confidence

AdaND OOD detector
        -> TimeCAPOODDetector = Linear(feature_dim, 2)

Gaussian noisy samples
        -> 对 time-series 输入加 Gaussian noise 后重新编码
```

detector 标签固定为：

```text
ID = 1
OOD / noisy = 0
```

base OOD score 使用：

```text
base_ood_score = 1 - max(softmax(base_logits))
```

默认 `threshold_type=adaptive`，扫描 `[0, 1)` 上每 `0.01` 的阈值，并选择 open-set variance 最小的阈值；`fixed` 阈值只作为 ablation。

### 在线更新

NTTA 流程是：

```text
base logits
        ↓
base OOD score + adaptive threshold
        ↓
original sample pseudo label: ID or OOD

time-series Gaussian noisy view
        ↓
fused embedding
        ↓
synthetic OOD label

original + noisy detector batch
        ↓
update Linear(feature_dim, 2) detector only
        ↓
warmup 后用 detector OOD score 得到 final unseen mask
```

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

### 输出口径

主实验默认是最保守的 gate 诊断：

```text
ntta_fusion = none
final_logits = base_logits
```

因此 `fusion=none` 的分类指标应该与 base 相同，NTTA 的主要输出是 detector 诊断：

- `ood_rate`
- `detector_id_rate`
- `threshold`
- `mean_detector_ood_score`
- `detector_update_count`
- `synthetic_noisy_count`

如果要让 NTTA 真正影响分类指标，必须显式使用：

```text
ntta_fusion = confidence_smoothing
```

它只在 detector 判为 OOD 的样本上把 base probability 向 train class prior 平滑。这是 ablation，不和默认 detector 诊断混写。

### 可调参数

```text
ntta_feature_source = fused
ntta_threshold_type = adaptive / fixed
ntta_fixed_threshold
ntta_queue_length
ntta_warmup_queue_steps
ntta_detector_lr
ntta_noise_std
ntta_num_noisy_views
ntta_fusion = none / confidence_smoothing
ntta_smoothing_strength
```

默认值按 NTTA 论文机制靠拢：

```text
detector_lr = 0.001
queue_length = 512
threshold_type = adaptive
fixed_threshold = 0.5
warmup_queue_steps = 1
noise_std = 0.5,1.0
num_noisy_views = 1
fusion = none,confidence_smoothing
```

不能写成：

```text
original NTTA reproduction
```

因为 TimeCAP 七数据集没有原论文的 CLIP image-text zero-shot 输入、图像噪声增强和原始 VLM 推理设定。

## TTRV Baseline

`--method ttrv` 复现 TTRV: Test-Time Reinforcement Learning for Vision Language Models 的核心机制，并迁移到 TimeCAP 架构。它不是原始 VLM 设定的完整复现，而是：

```text
TTRV-paper-adapted TimeCAP baseline
```

### 与原 TTRV 的对应关系

原 TTRV 在测试时对同一个 VLM 输入多次推理，基于输出频率和输出 empirical distribution entropy 构造无标签 reward，再用 GRPO 更新模型策略。

TimeCAP 中对应为：

```text
VLM policy
        -> MyStructuredModel base logits + lightweight class-policy adapter

VLM response
        -> sampled class action

multiple inferences per test sample
        -> multiple class rollouts from adapted class distribution

frequency reward
        -> sampled class 在 rollout empirical distribution 中的频率

low empirical entropy reward
        -> -entropy(empirical rollout class distribution)

GRPO relative advantage
        -> rollout reward 的 sample/batch normalized advantage
```

当前实现的 policy adapter 是：

```text
ttrv_adapter = linear:
    Linear(fused_embedding_dim, num_classes), zero init

ttrv_adapter = logit_bias:
    trainable class bias, zero init
```

base logits 保持冻结，只在测试流中更新 adapter。

### 在线更新

TTRV 流程是：

```text
base logits + fused embedding
        ↓
policy adapter 得到 adapted logits
        ↓
sample K class rollouts
        ↓
frequency reward + alpha * negative empirical entropy reward
        ↓
relative advantage
        ↓
clipped GRPO/PPO-style policy objective + KL-to-base penalty
        ↓
update adapter only
        ↓
base logits + updated adapter logits
        ↓
final prediction
```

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

### 可调参数

```text
ttrv_adapter = linear / logit_bias
ttrv_steps
ttrv_lr
ttrv_num_rollouts
ttrv_sample_temperature
ttrv_reward_alpha
ttrv_kl_beta
ttrv_clip_eps
ttrv_advantage_scope = batch / sample
```

当前默认主实验网格：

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

不能写成：

```text
original TTRV reproduction
```

因为 TimeCAP 七数据集没有原论文的 VLM 生成式 response、visual question answering prompt、object recognition prompt 和原始语言生成 policy。这里复现的是 test-time RL 更新思想在 TimeCAP class-policy 上的 adapted baseline。

## BATCLIP / VQ-TTT / SDA Adapted Baselines

这三项来自 `REMAINING_TTA_PAPER_REPRODUCTION_PLAN.md`，统一写成 `TimeCAP-adapted baseline`。它们都使用统一 `BaseF1 = MyStructuredModel + static evidence-context adapter`，并且：

- train labels 只用于 source/text/synthetic prototype 或 static adapter 拟合；
- tune split 只用于选择超参；
- test split 的在线更新、频率调制、synthetic-domain transform 都不读取 test label；
- 结果差也保留真实 non-base TTA 行，`best_tune.selection_policy = true_tta_no_base_fallback`。

### BATCLIP adapted

`--method batclip` 把 BATCLIP 的 bimodal online TTA 映射为：

```text
train summary_text class prototypes
        +
test-stream pseudo-label time-series EMA prototypes
        ↓
time/text cosine alignment logits
        ↓
base logits + alignment/entropy update
```

它不使用 TDA cache、DPE prototypes、LoRA 权重或 released in-context prediction。当前最小实现是 `batclip_adapter=linear` 的 feature/logit-level adapted baseline，不是 CLIP image/text prompt 的原样复现。

### VQ-TTT adapted

`--method vq_ttt` 把 VQ-TTT 的 visual-quality frequency modulation 映射为 time-series feature 的 identity-initialized FFT band gate：

```text
time_series vector
        ↓
low-rank FFT band gate
        ↓
quality-modulated time-series vector
        ↓
source time-series prototype logits + base logits
```

当前正式结果使用 `vq_ttt_filter=fft_low_rank`、`vq_ttt_lora_layers=none`。输出会记录 `mean_filter_delta` 和 `frequency_gate_norm`，用于确认 filter 不是 identity。它不是 MLLM vision encoder 的原始 VQ-TTT 复现。

### SDA adapted

`--method sda` 在没有现成 time-series diffusion model 的前提下实现非扩散 SDA proxy：

```text
train time-series class features
        ↓
class-conditional bootstrap + noise + perturb-recover smoothing
        ↓
synthetic-domain class prototypes
        ↓
test target perturb-recover transform
        ↓
base logits + synthetic-domain prototype logits
```

它只合成 time-series feature，不合成 summary/event 文本。输出中的 `sda.diffusion_note` 明确标记这是 non-diffusion SDA proxy，不能写成原论文完整复现。

## DPE-Strict Baseline

`--method dpe_strict` 是为了更严格贴近 DPE 论文机制新增的 baseline。它不是原论文的完全复现，而是把 DPE 的关键机制迁移到 TimeCAP 七数据集。

正式 DPE 入口和结果只保留 `dpe_strict`。普通 EMA-DPE、EMA-DPE + released in-context、DPE-strict + released in-context 只属于历史诊断/消融，不再作为 DPE 论文复现入口或正式结果展示。

### 与 DPE 论文的对应关系

```text
DPE paper textual prototypes
        -> summary_text 类均值初始化的 text prototypes

DPE paper visual prototypes
        -> time_series per-class priority queue prototypes

DPE paper image feature f_v
        -> 当前样本 time_series embedding
```

不能完全复现的部分：

- 原论文使用 CLIP class prompt template ensemble 初始化 textual prototypes；TimeCAP 七数据集没有这套 class prompt embedding。
- 原论文使用图像增强构造多视图；这里暂不做时序增强多视图。
- 原论文是 zero-shot CLIP 图像-文本设定；这里是已经训练好的 `MyStructuredModel` embedding 空间。

因此写作中只能称为：

```text
DPE-paper-adapted TimeCAP baseline
```

不能称为：

```text
original DPE reproduction
```

### Strict Prototype 初始化

在 `dpe_init_splits` 上收集模型输出。文本侧 prototype 用对应类别的 `summary_text` embedding 类均值初始化：

```text
text_prototype[class] = normalize(mean(summary_text_vec[class]))
```

time-series side 不从 train/init labels 直接初始化 prototype queue。它在测试流中从空 priority queue 开始，按 pseudo-label 和 entropy 逐步填充，这更接近 DPE 论文中 visual queue 的在线演化设定。

### Strict Prototype Inference

对测试样本先取：

```text
query_vec = time_series embedding
```

然后用同一个 `query_vec` 同时匹配两套 prototype：

```text
text_score[class] = query_vec · text_prototype[class]
time_score[class] = query_vec · time_queue_prototype[class]
time_affinity[class] = affinity_alpha * exp(-affinity_beta * (1 - time_score[class]))
strict_logits[class] = (text_score[class] + time_affinity[class]) / temperature
```

这比旧 `dpe` 更贴近 DPE 论文，因为原论文也是用当前 visual/image feature 同时匹配 textual prototype 和 visual prototype。

### Strict 在线更新

对每个测试样本：

1. 先用当前 prototype 得到 strict logits。
2. 用 base logits 得到 pseudo-label 和 normalized entropy。
3. 如果 entropy 小于 `dpe_strict_text_entropy_threshold`，用论文式 cumulative average 更新 text prototype：

```text
text_prototype = normalize((k - 1) * text_prototype + optimized_text_prototype)
k = k + 1
```

4. 将当前 `time_series` embedding 按 pseudo-label 放入该类 priority queue。
5. 每个类别队列最多保留 `dpe_strict_queue_size` 个低熵样本；新样本 entropy 更低时替换队列中最高熵样本。
6. time queue prototype 是队列内 embedding 的均值再 normalize。

这里没有使用真实 test label。

### Strict Residual Optimization

`dpe_strict` 可对当前样本做单步 prototype residual optimization：

```text
text_prototype* = normalize(text_prototype + text_residual)
time_prototype* = normalize(time_prototype + time_residual)
loss = entropy(strict_logits) + alignment_lambda * InfoNCE(text_prototype*, time_prototype*)
```

只更新当前样本临时 residual，不更新 `MyStructuredModel` 参数，也不把 residual 直接写回模型权重。随后在线演化使用优化后的 prototype 参与 text cumulative average。

### Strict 参数

可调参数包括：

```text
dpe_strict_temperature
dpe_strict_queue_size
dpe_strict_text_entropy_threshold
dpe_strict_affinity_alpha
dpe_strict_affinity_beta
dpe_strict_residual_steps
dpe_strict_residual_lr
dpe_strict_alignment_lambda
```

默认值按 DPE 论文的主要设置靠拢：

```text
temperature = 0.1
queue_size = 3
text_entropy_threshold = 0.1
affinity_alpha = 6.0
affinity_beta = 5.0
residual_steps = 1
residual_lr = 0.0005
alignment_lambda = 0.5
```

## Released In-Context Final Fusion

`gpt_predict_in-context` 是 TimeCAP 已发布的离线预测结果。当前实验只把它作为最后测试阶段 fusion。

### 输入

读取：

```text
dataset/*/gpt_predict_in-context/*.txt
```

每个文件解析成一个 hard label。代码把 hard label 转成 one-hot probability：

```text
llm_probs = one_hot(released_label)
llm_confidence = 1.0
coverage = 是否成功解析
```

可以用 `offline_llm_label_confidence < 1.0` 做 smoothing，但当前已跑结果主要是 one-hot。

### 与 base/TDA/DPE 融合

对 base-only in-context：

```text
input logits = base logits
```

对 TDA + in-context：

```text
input logits = TDA logits
```

对 DPE + in-context：

```text
input logits = DPE logits
```

最简单的 fusion 是：

```text
final_logits = input_logits + beta * llm_probs
```

如果使用 probability mixture 类规则，则会先把 input logits 转成概率，再和 `llm_probs` 混合。无论哪种规则，in-context 都只在 test split 最后一步进入。

### in-context 不做的事情

in-context 不参与：

- base 模型训练
- TDA cache 构建
- TDA 参数选择
- DPE prototype 初始化
- DPE prototype 在线更新
- DPE 参数选择

所以报告中应写：

```text
base
TDA baseline
DPE baseline
base + in-context
TDA baseline + in-context
DPE baseline + in-context
```

不要把 in-context 写成 DPE 或 TDA 的内部训练信号。

## 最终指标如何计算

每个方法最后都会产生 logits 或 probability：

```text
base logits
TDA logits
DPE logits
in-context fused logits/probs
```

然后统一计算：

```text
pred = argmax(prob)
F1 macro
F1 micro
Accuracy
AUROC
```

其中：

- `F1 macro` 是主指标，尤其关注类别不平衡时的少数类表现。
- `Accuracy` 容易被多数类拉高，只能辅助看。
- `AUROC` 反映概率排序质量；有时 AUROC 提升但 macro-F1 下降，说明排序变好但决策边界或类别分布仍有问题。

当前 `DPE-strict` 结果也要按 macro-F1 主指标判断，不能只看 AUROC/accuracy 宣称整体更好。

## 结果文件怎么读

### Base training run

每个训练 run 目录通常有：

```text
summary.json
best_model.pth
```

`summary.json` 记录模型配置、best epoch 和 base 指标。

### DPE-strict baseline

DPE-strict baseline 输出：

```text
dpe_strict_paper_adapted_expdoc_v1.json
```

关键字段：

- `eval_base`：同一个 checkpoint 的 base 指标。
- `best_tune`：验证集选出的 DPE-strict 配置。
- `eval_strict` / `eval_best`：test split 上用 `best_tune` 跑 DPE-strict 的指标。
- `eval_delta`：DPE-strict 相对 base 的变化。
- `dpe_strict.init_state`：prototype 初始化状态。

### TDA baseline + in-context

输出通常形如：

```text
cache_tta_llm_offline_incontext.json
```

关键字段：

- `best_tda_tune`：验证集选出的 TDA 配置。
- `base_test_metrics_before_incontext_tta`：base 指标。
- `test_tda_metrics_before_incontext_tta`：TDA baseline 指标。
- `test_metrics`：TDA + released in-context 最终指标。
- `test_delta`：最终指标相对 base 的变化。
- `test_tda_delta`：TDA baseline 相对 base 的变化。

## 统一 Base 口径重跑状态（2026-06-09）

正式统一口径已经写入评估脚本：

```text
python experiments/time_series_multimodal_tta/src/fnspid/ttt_structured_only.py \
  --static_base_stage evidence_context_adapter
```

并且当前默认值就是 `evidence_context_adapter`。所有 TTA/TTT baseline 的 `eval_base` / `BaseF1` 应来自同一个 static evidence-context base；即使 TTA 效果变差，也必须保留真实 TTA 输出，不能回退到 base。

正式 `*_static_evctx_base.json` 产物已经完成重跑，并通过严格审计：

```text
checked_files = 79
missing_files = 0
bad_count = 0
negative_f1_deltas_preserved = 39
```

审计含义：

- 7 个主数据集全部覆盖；finance 数据集额外包含 `finance event-context`；DPE 只保留严谨复现入口 `DPE-strict`，因此正式文件数为 79。
- 每个数据集内部所有 baseline 的 `BaseF1` 完全一致，来自同一个 static evidence-context base。
- 未发现 `fallback_source=base`、`selection_guard=base_fallback` 或 `selected_nonbase=false` 等 base fallback 标记。
- 52 个 macro-F1 负 delta 被原样保留，说明没有因为 TTA 结果变差而回退到 base。

### 统一 BaseF1 一致性（正式 static evidence-context base）

| dataset | unique_base_f1_min | unique_base_f1_max | span | checked_rows |
|---|---:|---:|---:|---:|
| `finance_sp500` | 0.3944 | 0.3944 | 0.0000 | 12 |
| `finance_nikkei` | 0.4820 | 0.4820 | 0.0000 | 12 |
| `weather_ny` | 0.6387 | 0.6387 | 0.0000 | 11 |
| `weather_sf` | 0.5982 | 0.5982 | 0.0000 | 11 |
| `weather_hs` | 0.6039 | 0.6039 | 0.0000 | 11 |
| `healthcare_mortality` | 0.7219 | 0.7219 | 0.0000 | 11 |
| `healthcare_positive` | 0.9128 | 0.9128 | 0.0000 | 11 |

### 所有 TTA/TTT Baseline 汇总（正式统一 Base）

| baseline family | datasets | mean_delta | min_delta | max_delta | wins | artifact |
|---|---:|---:|---:|---:|---:|---|
| TDA cache | 7 | 0.0049 | -0.0574 | 0.0748 | 4/7 | `cache_tta_static_evctx_base.json` |
| finance event-context | 2 | -0.0227 | -0.0265 | -0.0189 | 0/2 | `cache_tta_event_context_static_evctx_base.json` |
| LoRA-TTT | 7 | 0.0006 | 0.0000 | 0.0044 | 1/7 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | 7 | -0.0294 | -0.1408 | 0.1183 | 2/7 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | 7 | -0.0204 | -0.1983 | 0.0222 | 5/7 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | 7 | 0.0000 | 0.0000 | 0.0000 | 0/7 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | 7 | -0.1081 | -0.3171 | -0.0271 | 0/7 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | 7 | -0.0047 | -0.0397 | 0.0100 | 3/7 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | 7 | -0.1043 | -0.3515 | -0.0084 | 0/7 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | 7 | -0.0273 | -0.0804 | 0.0196 | 1/7 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | 7 | 0.0161 | -0.0854 | 0.1789 | 5/7 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | 7 | 0.0154 | -0.0349 | 0.0920 | 4/7 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |

### 所有 TTA/TTT Baseline 明细（正式统一 Base）

| family | dataset | BaseF1 | ResultF1 | Delta | Accuracy | AUROC | artifact |
|---|---|---:|---:|---:|---:|---:|---|
| TDA cache | `finance_sp500` | 0.3944 | 0.3995 | 0.0051 | 0.5709 | 0.5630 | `cache_tta_static_evctx_base.json` |
| finance event-context | `finance_sp500` | 0.3944 | 0.3756 | -0.0189 | 0.6478 | 0.5784 | `cache_tta_event_context_static_evctx_base.json` |
| LoRA-TTT | `finance_sp500` | 0.3944 | 0.3944 | 0.0000 | 0.6032 | 0.5854 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | `finance_sp500` | 0.3944 | 0.3074 | -0.0871 | 0.7449 | 0.5366 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | `finance_sp500` | 0.3944 | 0.4012 | 0.0067 | 0.6275 | 0.5913 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | `finance_sp500` | 0.3944 | 0.3944 | 0.0000 | 0.6032 | 0.5855 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | `finance_sp500` | 0.3944 | 0.3518 | -0.0426 | 0.5749 | 0.5383 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | `finance_sp500` | 0.3944 | 0.4011 | 0.0066 | 0.6154 | 0.5872 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | `finance_sp500` | 0.3944 | 0.2835 | -0.1109 | 0.7368 | 0.5709 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | `finance_sp500` | 0.3944 | 0.3418 | -0.0526 | 0.6518 | 0.5797 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | `finance_sp500` | 0.3944 | 0.3275 | -0.0669 | 0.6721 | 0.5761 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | `finance_sp500` | 0.3944 | 0.3907 | -0.0037 | 0.6356 | 0.5592 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |
| TDA cache | `finance_nikkei` | 0.4820 | 0.4704 | -0.0116 | 0.5668 | 0.6525 | `cache_tta_static_evctx_base.json` |
| finance event-context | `finance_nikkei` | 0.4820 | 0.4555 | -0.0265 | 0.5749 | 0.6530 | `cache_tta_event_context_static_evctx_base.json` |
| LoRA-TTT | `finance_nikkei` | 0.4820 | 0.4820 | 0.0000 | 0.5870 | 0.6736 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | `finance_nikkei` | 0.4820 | 0.4818 | -0.0002 | 0.7045 | 0.5638 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | `finance_nikkei` | 0.4820 | 0.4833 | 0.0013 | 0.6073 | 0.6716 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | `finance_nikkei` | 0.4820 | 0.4820 | 0.0000 | 0.5870 | 0.6736 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | `finance_nikkei` | 0.4820 | 0.1648 | -0.3171 | 0.1619 | 0.5076 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | `finance_nikkei` | 0.4820 | 0.4795 | -0.0024 | 0.5951 | 0.6833 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | `finance_nikkei` | 0.4820 | 0.1305 | -0.3515 | 0.1862 | 0.6371 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | `finance_nikkei` | 0.4820 | 0.4389 | -0.0431 | 0.5263 | 0.6676 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | `finance_nikkei` | 0.4820 | 0.3965 | -0.0854 | 0.5587 | 0.6470 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | `finance_nikkei` | 0.4820 | 0.4471 | -0.0349 | 0.5789 | 0.6130 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |
| TDA cache | `weather_ny` | 0.6387 | 0.6611 | 0.0223 | 0.7287 | 0.7738 | `cache_tta_static_evctx_base.json` |
| LoRA-TTT | `weather_ny` | 0.6387 | 0.6387 | 0.0000 | 0.7074 | 0.7627 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | `weather_ny` | 0.6387 | 0.4979 | -0.1408 | 0.8112 | 0.6219 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | `weather_ny` | 0.6387 | 0.6502 | 0.0115 | 0.7234 | 0.7621 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | `weather_ny` | 0.6387 | 0.6387 | 0.0000 | 0.7074 | 0.7619 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | `weather_ny` | 0.6387 | 0.4887 | -0.1500 | 0.5186 | 0.7420 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | `weather_ny` | 0.6387 | 0.6342 | -0.0045 | 0.7021 | 0.7618 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | `weather_ny` | 0.6387 | 0.5113 | -0.1274 | 0.5452 | 0.6941 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | `weather_ny` | 0.6387 | 0.5583 | -0.0804 | 0.6064 | 0.7595 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | `weather_ny` | 0.6387 | 0.6546 | 0.0159 | 0.7447 | 0.7822 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | `weather_ny` | 0.6387 | 0.6456 | 0.0069 | 0.7314 | 0.7763 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |
| TDA cache | `weather_sf` | 0.5982 | 0.5923 | -0.0059 | 0.6117 | 0.6560 | `cache_tta_static_evctx_base.json` |
| LoRA-TTT | `weather_sf` | 0.5982 | 0.5982 | 0.0000 | 0.6197 | 0.6807 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | `weather_sf` | 0.5982 | 0.5504 | -0.0477 | 0.6569 | 0.5550 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | `weather_sf` | 0.5982 | 0.3999 | -0.1983 | 0.4043 | 0.6535 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | `weather_sf` | 0.5982 | 0.5982 | 0.0000 | 0.6197 | 0.6810 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | `weather_sf` | 0.5982 | 0.5404 | -0.0578 | 0.5479 | 0.6330 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | `weather_sf` | 0.5982 | 0.6073 | 0.0092 | 0.6303 | 0.6950 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | `weather_sf` | 0.5982 | 0.5427 | -0.0555 | 0.5479 | 0.6655 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | `weather_sf` | 0.5982 | 0.6178 | 0.0196 | 0.6649 | 0.6297 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | `weather_sf` | 0.5982 | 0.6321 | 0.0340 | 0.7021 | 0.7224 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | `weather_sf` | 0.5982 | 0.6379 | 0.0397 | 0.6888 | 0.7003 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |
| TDA cache | `weather_hs` | 0.6039 | 0.6106 | 0.0067 | 0.6489 | 0.6948 | `cache_tta_static_evctx_base.json` |
| LoRA-TTT | `weather_hs` | 0.6039 | 0.6083 | 0.0044 | 0.6516 | 0.6986 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | `weather_hs` | 0.6039 | 0.5206 | -0.0833 | 0.7394 | 0.6416 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | `weather_hs` | 0.6039 | 0.6261 | 0.0222 | 0.6729 | 0.7043 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | `weather_hs` | 0.6039 | 0.6039 | 0.0000 | 0.6463 | 0.7025 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | `weather_hs` | 0.6039 | 0.5768 | -0.0271 | 0.6117 | 0.6780 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | `weather_hs` | 0.6039 | 0.6139 | 0.0100 | 0.6622 | 0.7026 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | `weather_hs` | 0.6039 | 0.5955 | -0.0084 | 0.6277 | 0.7053 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | `weather_hs` | 0.6039 | 0.5813 | -0.0226 | 0.6064 | 0.7032 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | `weather_hs` | 0.6039 | 0.6044 | 0.0005 | 0.6569 | 0.7084 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | `weather_hs` | 0.6039 | 0.5986 | -0.0053 | 0.6330 | 0.7015 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |
| TDA cache | `healthcare_mortality` | 0.7219 | 0.7967 | 0.0748 | 0.8800 | 0.9369 | `cache_tta_static_evctx_base.json` |
| LoRA-TTT | `healthcare_mortality` | 0.7219 | 0.7219 | 0.0000 | 0.8133 | 0.9600 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | `healthcare_mortality` | 0.7219 | 0.8402 | 0.1183 | 0.9200 | 0.9569 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | `healthcare_mortality` | 0.7219 | 0.7357 | 0.0138 | 0.8267 | 0.9600 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | `healthcare_mortality` | 0.7219 | 0.7219 | 0.0000 | 0.8133 | 0.9600 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | `healthcare_mortality` | 0.7219 | 0.6233 | -0.0986 | 0.7200 | 0.8200 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | `healthcare_mortality` | 0.7219 | 0.6822 | -0.0397 | 0.7867 | 0.9292 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | `healthcare_mortality` | 0.7219 | 0.6577 | -0.0642 | 0.7600 | 0.8969 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | `healthcare_mortality` | 0.7219 | 0.7219 | 0.0000 | 0.8133 | 0.9492 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | `healthcare_mortality` | 0.7219 | 0.9008 | 0.1789 | 0.9467 | 0.9923 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | `healthcare_mortality` | 0.7219 | 0.8139 | 0.0920 | 0.8933 | 0.9831 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |
| TDA cache | `healthcare_positive` | 0.9128 | 0.8554 | -0.0574 | 0.8588 | 0.9800 | `cache_tta_static_evctx_base.json` |
| LoRA-TTT | `healthcare_positive` | 0.9128 | 0.9128 | 0.0000 | 0.9176 | 0.9897 | `lora_ttt_timecap_adapted_static_evctx_base.json` |
| NTTA classification | `healthcare_positive` | 0.9128 | 0.9477 | 0.0348 | 0.9529 | 0.9845 | `noisy_tta_timecap_adapted_classification_static_evctx_base.json` |
| TTRV | `healthcare_positive` | 0.9128 | 0.9128 | 0.0000 | 0.9176 | 0.9891 | `ttrv_timecap_adapted_static_evctx_base.json` |
| TPT | `healthcare_positive` | 0.9128 | 0.9128 | 0.0000 | 0.9176 | 0.9891 | `tpt_entropy_minimization_static_evctx_base.json` |
| DPE-strict | `healthcare_positive` | 0.9128 | 0.8496 | -0.0632 | 0.8588 | 0.9279 | `dpe_strict_paper_adapted_static_evctx_base.json` |
| BATCLIP adapted | `healthcare_positive` | 0.9128 | 0.9009 | -0.0119 | 0.9059 | 0.9842 | `batclip_bimodal_online_tta_static_evctx_base.json` |
| VQ-TTT adapted | `healthcare_positive` | 0.9128 | 0.9009 | -0.0119 | 0.9059 | 0.9697 | `vq_ttt_timecap_adapted_static_evctx_base.json` |
| SDA adapted | `healthcare_positive` | 0.9128 | 0.9009 | -0.0119 | 0.9059 | 0.9861 | `sda_synthetic_domain_alignment_static_evctx_base.json` |
| released in-context | `healthcare_positive` | 0.9128 | 0.9485 | 0.0357 | 0.9529 | 0.9903 | `mystructured_released_incontext_static_evctx_base.json` |
| TDA + released in-context | `healthcare_positive` | 0.9128 | 0.9257 | 0.0129 | 0.9294 | 0.9570 | `cache_tta_llm_offline_incontext_static_evctx_base.json` |

下面 2026-06-08 的表是历史 mixed-base diagnostic，只能用于确认“真实负 delta 被保留、没有回退到 base”，不能作为正式统一 `BaseF1` 比较。

## 历史 mixed-base diagnostic 结果（2026-06-08，非正式统一 Base 比较）

本节记录 2026-06-08 按新要求重跑后的结果。新要求是：

```text
selection_min_delta 只作为诊断字段；
如果 TTA/TTT 效果不好，也必须保留真实 TTA/TTT 输出，不能回退到 base。
```

字段级审计结果：

```text
checked_files = 156
bad_count = 0
negative_f1_deltas_preserved = 76
```

也就是说，新产物中没有 `fallback_source=base`、`selection_guard=base_fallback` 或 `selected_nonbase=false`，并且负 delta 被真实保留。旧的 historical guarded 文件仍保留在 run 目录中，但当前结果应引用下表中的 `*_no_base.json`、`*_classification_no_base.json`、`*_tda_fallback.json` 产物。

### 所有 TTA/TTT Baseline 汇总（历史 mixed-base diagnostic）

这里记录的是全部 TTA/TTT baseline 的历史 mixed-base diagnostic 结果，不只是 DPE。DPE 相关项只保留 `DPE-strict`，其它非严谨复现 DPE 变体不再作为 DPE 结果展示。这些 `base_f1` 来自当时各 runner 的 mixed base 口径，不能作为正式统一 `BaseF1` 比较；`mean_delta` / `min_delta` / `max_delta` 只说明当时真实 TTA/TTT 输出被保留，没有因为效果差回退到 base。

| baseline family | datasets | mean_delta | min_delta | max_delta | wins | artifact |
|---|---:|---:|---:|---:|---:|---|
| TDA cache | 7 | -0.0302 | -0.1108 | 0.0142 | 2/7 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| finance event-context | 2 | -0.0268 | -0.0464 | -0.0071 | 0/2 | `cache_tta_event_context_guarded_tda_fallback.json` |
| LoRA-TTT | 7 | 0.0049 | 0.0000 | 0.0130 | 5/7 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| NTTA classification | 7 | -0.0442 | -0.1519 | 0.0511 | 3/7 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| TTRV | 7 | -0.0195 | -0.1554 | 0.0222 | 2/7 | `ttrv_timecap_adapted_no_base.json` |
| TPT | 7 | -0.0001 | -0.0023 | 0.0019 | 1/7 | `tpt_entropy_minimization_no_base.json` |
| DPE-strict | 7 | -0.0879 | -0.1606 | -0.0264 | 0/7 | `dpe_strict_paper_adapted_no_base.json` |

### Unified 主协议

`run_unified_tta_ttt.py --action audit --strict --show_warnings` 结果为 7/7 `ok`，无 unified protocol warning。

| dataset | base_f1 | final_f1 | delta | artifact |
|---|---:|---:|---:|---|
| `weather_ny` | 0.6298 | 0.6714 | 0.0416 | `offline_fixed_minority_boost_gate_tda_fallback.json` |
| `weather_sf` | 0.5644 | 0.6641 | 0.0997 | `offline_fixed_minority_boost_gate_tda_fallback.json` |
| `weather_hs` | 0.6367 | 0.6571 | 0.0203 | `offline_fixed_minority_boost_gate_tda_fallback.json` |
| `healthcare_mortality` | 0.7764 | 0.8419 | 0.0656 | `offline_fixed_minority_boost_gate_tda_fallback.json` |
| `healthcare_positive` | 0.9377 | 0.9370 | -0.0008 | `offline_fixed_minority_boost_gate_tda_fallback.json` |
| `finance_sp500` | 0.3771 | 0.3771 | 0.0000 | `summary.json` |
| `finance_nikkei` | 0.4829 | 0.4829 | 0.0000 | `summary.json` |

### Offline Gate Ablation

下表每个方法单元格为 `result_f1 (delta)`。所有 fallback 都是 `tda`，不是 `base`。`meta_reliability_gate` 是 diagnostic scope 产物，summarizer 会提示它不是 main fixed protocol；这不是 base fallback。

| dataset | base | no_agreement_hard | agreement_hard | minority_boost | reliability_weighted | support_routed_reliability |
|---|---:|---:|---:|---:|---:|---:|
| `finance_sp500` | 0.3815 | 0.3437 (-0.0378) | 0.4017 (0.0202) | 0.3978 (0.0163) | 0.3437 (-0.0378) | 0.4131 (0.0316) |
| `finance_nikkei` | 0.5020 | 0.3891 (-0.1130) | 0.4579 (-0.0442) | 0.4625 (-0.0396) | 0.3925 (-0.1095) | 0.4338 (-0.0682) |
| `weather_ny` | 0.6298 | 0.6762 (0.0464) | 0.6662 (0.0364) | 0.6714 (0.0416) | 0.6810 (0.0512) | 0.6690 (0.0393) |
| `weather_sf` | 0.5644 | 0.6717 (0.1073) | 0.6523 (0.0879) | 0.6641 (0.0997) | 0.6790 (0.1146) | 0.6565 (0.0921) |
| `weather_hs` | 0.6367 | 0.6161 (-0.0206) | 0.6567 (0.0199) | 0.6571 (0.0203) | 0.6220 (-0.0148) | 0.6289 (-0.0078) |
| `healthcare_mortality` | 0.7764 | 0.9467 (0.1704) | 0.8419 (0.0656) | 0.8419 (0.0656) | 0.9467 (0.1704) | 0.8419 (0.0656) |
| `healthcare_positive` | 0.9377 | 0.9215 (-0.0162) | 0.9492 (0.0115) | 0.9370 (-0.0008) | 0.9227 (-0.0150) | 0.9248 (-0.0129) |

### 所有 TTA/TTT Baseline 明细（历史 mixed-base diagnostic）

下表是全部 baseline 的逐数据集历史 mixed-base diagnostic 结果，不只是 DPE。所有文件都经过字段级检查：选中的配置必须是真实 TTA/TTT 行，不能是 `alpha=0`、`fusion=none`、零 LoRA delta、零 adapter delta 或 DPE base row。正式论文表格使用上方 2026-06-09 的统一 `BaseF1 = MyStructuredModel + static evidence-context adapter` 重跑结果。

| family | dataset | base_f1 | result_f1 | delta | artifact |
|---|---|---:|---:|---:|---|
| TDA cache | `finance_sp500` | 0.3815 | 0.3745 | -0.0070 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| TDA cache | `finance_nikkei` | 0.3560 | 0.3424 | -0.0136 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| TDA cache | `weather_ny` | 0.6298 | 0.5513 | -0.0785 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| TDA cache | `weather_sf` | 0.5644 | 0.5644 | 0.0001 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| TDA cache | `weather_hs` | 0.6367 | 0.6210 | -0.0158 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| TDA cache | `healthcare_mortality` | 0.7475 | 0.7617 | 0.0142 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| TDA cache | `healthcare_positive` | 0.8902 | 0.7794 | -0.1108 | `cache_tta_guarded_delta002_prior_log_probs_query_cache_gate_no_base.json` |
| finance event-context | `finance_sp500` | 0.3815 | 0.3350 | -0.0464 | `cache_tta_event_context_guarded_tda_fallback.json` |
| finance event-context | `finance_nikkei` | 0.3560 | 0.3489 | -0.0071 | `cache_tta_event_context_guarded_tda_fallback.json` |
| LoRA-TTT | `finance_sp500` | 0.3259 | 0.3278 | 0.0019 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| LoRA-TTT | `finance_nikkei` | 0.3297 | 0.3297 | 0.0000 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| LoRA-TTT | `weather_ny` | 0.6383 | 0.6450 | 0.0068 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| LoRA-TTT | `weather_sf` | 0.6267 | 0.6348 | 0.0081 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| LoRA-TTT | `weather_hs` | 0.6039 | 0.6083 | 0.0044 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| LoRA-TTT | `healthcare_mortality` | 0.6698 | 0.6698 | 0.0000 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| LoRA-TTT | `healthcare_positive` | 0.8762 | 0.8891 | 0.0130 | `lora_ttt_timecap_adapted_sample_full_no_base.json` |
| NTTA classification | `finance_sp500` | 0.3259 | 0.2846 | -0.0413 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| NTTA classification | `finance_nikkei` | 0.3297 | 0.3349 | 0.0051 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| NTTA classification | `weather_ny` | 0.6383 | 0.4864 | -0.1519 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| NTTA classification | `weather_sf` | 0.6267 | 0.5303 | -0.0964 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| NTTA classification | `weather_hs` | 0.6039 | 0.5206 | -0.0833 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| NTTA classification | `healthcare_mortality` | 0.6698 | 0.7208 | 0.0511 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| NTTA classification | `healthcare_positive` | 0.8762 | 0.8832 | 0.0070 | `noisy_tta_timecap_adapted_classification_no_base.json` |
| TTRV | `finance_sp500` | 0.3259 | 0.3108 | -0.0151 | `ttrv_timecap_adapted_no_base.json` |
| TTRV | `finance_nikkei` | 0.3297 | 0.3254 | -0.0043 | `ttrv_timecap_adapted_no_base.json` |
| TTRV | `weather_ny` | 0.6383 | 0.6544 | 0.0162 | `ttrv_timecap_adapted_no_base.json` |
| TTRV | `weather_sf` | 0.6267 | 0.4713 | -0.1554 | `ttrv_timecap_adapted_no_base.json` |
| TTRV | `weather_hs` | 0.6039 | 0.6261 | 0.0222 | `ttrv_timecap_adapted_no_base.json` |
| TTRV | `healthcare_mortality` | 0.6698 | 0.6698 | 0.0000 | `ttrv_timecap_adapted_no_base.json` |
| TTRV | `healthcare_positive` | 0.8762 | 0.8762 | 0.0000 | `ttrv_timecap_adapted_no_base.json` |
| TPT | `finance_sp500` | 0.3259 | 0.3278 | 0.0019 | `tpt_entropy_minimization_no_base.json` |
| TPT | `finance_nikkei` | 0.3297 | 0.3297 | 0.0000 | `tpt_entropy_minimization_no_base.json` |
| TPT | `weather_ny` | 0.6383 | 0.6383 | 0.0000 | `tpt_entropy_minimization_no_base.json` |
| TPT | `weather_sf` | 0.6267 | 0.6244 | -0.0023 | `tpt_entropy_minimization_no_base.json` |
| TPT | `weather_hs` | 0.6039 | 0.6039 | 0.0000 | `tpt_entropy_minimization_no_base.json` |
| TPT | `healthcare_mortality` | 0.6698 | 0.6698 | 0.0000 | `tpt_entropy_minimization_no_base.json` |
| TPT | `healthcare_positive` | 0.8762 | 0.8762 | 0.0000 | `tpt_entropy_minimization_no_base.json` |
| DPE-strict | `finance_sp500` | 0.3259 | 0.2995 | -0.0264 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `finance_nikkei` | 0.3297 | 0.1707 | -0.1590 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `weather_ny` | 0.6383 | 0.4777 | -0.1606 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `weather_sf` | 0.6267 | 0.5586 | -0.0680 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `weather_hs` | 0.6039 | 0.5768 | -0.0271 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `healthcare_mortality` | 0.6698 | 0.5469 | -0.1229 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `healthcare_positive` | 0.8762 | 0.8246 | -0.0516 | `dpe_strict_paper_adapted_no_base.json` |

## 写论文时的推荐表述

推荐写法：

```text
We compare against two training-free test-time adaptation baselines:
historical-cache TDA and dual-prototype evolving DPE. Both operate after the
fixed MyStructuredModel encoder/classifier and are not components of our
proposed fusion method.
```

中文对应：

```text
我们将 TDA 和 DPE 都作为 training-free TTA baseline。二者都作用在固定的
MyStructuredModel encoder/classifier 输出之后，不作为新融合方法的内部组件。
```

不推荐写法：

```text
我们的 DPE 融合方法 ...
DPE 是当前主方法 ...
使用 TDA confidence 辅助新方法 ...
```

这些会混淆 baseline 和 proposed method。
