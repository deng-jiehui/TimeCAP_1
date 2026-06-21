# DPE Baseline 差异说明

本文档专门说明当前代码里的 DPE baseline 与 DPE 论文原方法之间的差异，以及 `dpe` 和 `dpe_strict` 两个实现口径之间的差异。

## 结论先行

当前项目里 DPE 只作为 TTA baseline，不作为我们的新融合方法组件。

代码里现在有两个 DPE 口径：

```text
--method dpe
    旧版 TimeCAP EMA 迁移 baseline

--method dpe_strict
    更贴近 DPE 论文机制的 TimeCAP-adapted baseline
```

写作时必须区分：

```text
dpe        = DPE-inspired / EMA dual prototype baseline
dpe_strict = DPE-paper-adapted TimeCAP baseline
```

不能把二者写成：

```text
original DPE reproduction
```

原因是 TimeCAP 七数据集不是 CLIP 图像-文本 zero-shot 分类设置，没有原论文里的图像输入、CLIP class prompt template ensemble、图像增强多视图。

## 原 DPE 论文在做什么

原 DPE 面向 CLIP/VLM 测试时泛化。核心流程是：

```text
CLIP image feature
        ↓
同时匹配 textual prototypes 和 visual prototypes
        ↓
prototype-based prediction
        ↓
每个 test sample 做 prototype residual optimization
        ↓
在线更新 textual prototypes 和 visual prototype queues
```

原论文的关键组件：

- textual prototypes：由多个 class prompt template 经 CLIP text encoder 得到，并做 prompt ensemble。
- visual prototypes：每个类别维护一个 priority queue，保存低 entropy 的 test image features。
- prototype inference：用当前 image feature 同时匹配 textual prototypes 和 visual prototypes。
- textual evolution：使用 cumulative average 更新 textual prototypes。
- visual evolution：使用 per-class priority queue 更新 visual prototypes。
- residual learning：对当前样本引入 textual residual 和 visual residual，优化 entropy loss 与跨模态 alignment loss。
- sample selection：主要基于 normalized entropy 过滤低置信样本。

## 当前 `--method dpe` 的实现

`dpe` 是较早接入的 TimeCAP EMA 迁移 baseline。它的目标是先把双原型机制跑通，因此实现比原论文简化很多。

输入：

```text
time-series side = time_series (+ optional frequency)
text side        = exactly one of summary_text / evidence / event / event_context
```

当前七数据集主实验默认：

```text
time-series side = time_series
text side        = summary_text
```

初始化：

```text
time_series prototype[class] = normalize(mean(time_series_vec[class]))
text prototype[class]        = normalize(mean(summary_text_vec[class]))
```

推理：

```text
time_logits = cosine(time_series_vec, time_series_prototypes) / temperature
text_logits = cosine(text_vec, text_prototypes) / temperature
proto_logits = weighted_average(time_logits, text_logits)
dpe_logits = base_logits + alpha * proto_logits
```

在线更新：

```text
prototype[class] = normalize(momentum * old_prototype + (1 - momentum) * current_vector)
```

可靠样本筛选：

```text
final confidence >= threshold
and time-side prototype prediction == text-side prototype prediction
```

这个版本的特点：

- 有 dual prototype，但更新是 EMA，不是论文的 cumulative average + priority queue。
- time-side 和 text-side 各自用自己的 query 匹配自己的 prototype。
- 最终结果是 `base_logits + alpha * proto_logits`，而不是原论文的纯 prototype-based inference。
- 没有 residual optimization。
- 没有 priority queue。
- 没有图像增强多视图。
- 没有 CLIP prompt ensemble。

因此它应写作：

```text
DPE-inspired EMA dual prototype baseline
```

## 当前 `--method dpe_strict` 的实现

`dpe_strict` 是为了更严格贴近 DPE 论文机制新增的 TimeCAP-adapted baseline。

它的对应关系是：

```text
DPE paper textual prototypes
        -> summary_text 类均值初始化的 text prototypes

DPE paper visual prototypes
        -> time_series per-class priority queue prototypes

DPE paper image feature f_v
        -> 当前样本 time_series embedding
```

初始化：

```text
text_prototype[class] = normalize(mean(summary_text_vec[class]))
time queue[class]     = empty queue
```

注意：`dpe_strict` 的 time-side queue 从空队列开始在线填充，而不是直接用 train/init label 初始化。这更接近原 DPE 论文中 visual prototype queue 的测试流演化设定。

推理：

```text
query_vec = time_series embedding

text_score[class] = query_vec · text_prototype[class]
time_score[class] = query_vec · time_queue_prototype[class]
time_affinity[class] = affinity_alpha * exp(-affinity_beta * (1 - time_score[class]))

strict_logits[class] = (text_score[class] + time_affinity[class]) / temperature
```

这点比 `dpe` 更接近原 DPE：原论文也是用当前 image feature 同时匹配 textual prototypes 和 visual prototypes。

text prototype 在线更新：

```text
text_prototype = normalize((k - 1) * text_prototype + optimized_text_prototype)
k = k + 1
```

time-side queue 在线更新：

```text
pseudo_label = argmax(base_logits)
entropy = normalized_entropy(base_logits)

if queue[pseudo_label] not full:
    push(time_series_vec, entropy)
else if entropy < worst_entropy_in_queue:
    replace worst item

time_queue_prototype[class] = normalize(mean(queue[class]))
```

residual optimization：

```text
text_prototype* = normalize(text_prototype + text_residual)
time_prototype* = normalize(time_prototype + time_residual)
loss = entropy(strict_logits) + alignment_lambda * InfoNCE(text_prototype*, time_prototype*)
```

只更新当前样本临时 residual，不更新 `MyStructuredModel` 参数。

这个版本比 `dpe` 更严格的地方：

- text prototype 使用 cumulative average，不用 EMA。
- time-side prototype 使用 per-class priority queue，不用 EMA。
- inference 使用 `time_series query -> text/time prototypes`，更接近 CLIP image feature 的角色。
- 加入 prototype residual optimization。
- 使用 normalized entropy 作为更新依据。
- 不把 prototype logits 加到 base logits 上，而是走 prototype-based inference。

仍然不能完全复现原论文的地方：

- 没有 CLIP class prompt template ensemble。
- 没有图像增强多视图。
- 没有 zero-shot CLIP 图像-文本输入。
- `summary_text` 是样本级 GPT summary embedding，不是 class-name prompt embedding。
- 当前 `time_series` embedding 来自已训练好的 `MyStructuredModel`，不是 CLIP visual encoder。

因此它应写作：

```text
DPE-paper-adapted TimeCAP baseline
```

## 三者差异表

| 维度 | 原 DPE 论文 | 当前 `dpe` | 当前 `dpe_strict` |
|---|---|---|---|
| 应用对象 | CLIP/VLM 图像-文本分类 | TimeCAP 多模态时序 | TimeCAP 多模态时序 |
| textual prototype 来源 | CLIP class prompt template ensemble | `summary_text`/text-side 类均值 | `summary_text` 类均值 |
| visual/time prototype 来源 | test image feature priority queue | `time_series` 类均值 + EMA | `time_series` per-class priority queue |
| query feature | CLIP image feature | time/text 各自 query | `time_series` query |
| 推理形式 | prototype-based inference | `base_logits + alpha * proto_logits` | prototype-based inference |
| text prototype 更新 | cumulative average | EMA | cumulative average |
| visual/time 更新 | priority queue | EMA | priority queue |
| 样本筛选 | normalized entropy | final confidence + 双侧一致 | base normalized entropy |
| residual optimization | 有 | 无 | 有 |
| model 参数更新 | 不更新 CLIP 权重，只优化 prototype residual | 不更新 | 不更新 |
| 是否使用 TDA | 否 | 否 | 否 |
| 是否使用 in-context | 否 | 否；`dpe_incontext` 是最后融合变体 | 否；`dpe_strict_incontext` 是最后融合变体 |
| 推荐写法 | original DPE | DPE-inspired EMA baseline | DPE-paper-adapted baseline |

## 与 In-Context 的关系

`gpt_predict_in-context` 只作为最后测试阶段 fusion 或对比，不参与：

- DPE prototype 初始化
- DPE prototype 更新
- DPE 参数选择
- DPE 样本筛选
- DPE residual optimization

对应实现：

```text
--method dpe_incontext
    先跑旧 EMA-DPE，再做 released in-context final fusion

--method dpe_strict_incontext
    先跑 DPE-strict，再做 released in-context final fusion
```

这两个都不是把 in-context 接进 DPE 内部。

## 当前实验应如何报告

主表建议分开写：

```text
MyStructuredModel base
MyStructuredModel + TDA baseline
MyStructuredModel + DPE EMA baseline
MyStructuredModel + DPE-strict baseline
MyStructuredModel + in-context final fusion
MyStructuredModel + TDA/DPE/DPE-strict + in-context final fusion
```

不要写成：

```text
our DPE fusion method
```

因为 DPE 现在只是 baseline。

## 当前 DPE 重跑结果（2026-06-08）

本节记录 2026-06-08 按 no-base-fallback 要求重跑后的 DPE 相关结果。选择规则现在强制选择真实非 base DPE 行：

全部 TTA/TTT baseline 的总览和逐数据集明细，包括 TDA cache、finance event-context、LoRA-TTT、NTTA、TTRV、TPT 以及 DPE 系列，统一记录在 `ARCHITECTURE_AND_TTA_BASELINES.md` 的“所有 TTA/TTT Baseline 汇总”和“所有 TTA/TTT Baseline 明细”小节中；本文档只展开 DPE 口径差异和 DPE 相关结果。

- `dpe` / `dpe_incontext`：`alpha > 0`，且 test 流中 prototype 有实际更新。
- `dpe_strict` / `dpe_strict_incontext`：`best_tune.base_row=false`，且 test 流中 `num_updates` / `time_queue_update_count` 大于 0。
- `selection_min_delta` 只记录是否满足阈值，不再触发回退到 base。

字段级审计确认这些新产物没有 `selection_guard=base_fallback` 或 `selected_nonbase=false`。表中 `delta` 是相对同一 checkpoint 的 `eval_base.f1_macro`。

| method | dataset | base_f1 | result_f1 | delta | selected_config | test_updates | artifact |
|---|---|---:|---:|---:|---|---:|---|
| DPE EMA | `finance_sp500` | 0.3259 | 0.2782 | -0.0477 | `alpha=1.0, T=0.05, mom=0.9` | 131 | `dpe_dual_prototype_evolving_no_base.json` |
| DPE EMA | `finance_nikkei` | 0.3297 | 0.3338 | 0.0041 | `alpha=0.25, T=0.5, mom=0.99` | 17 | `dpe_dual_prototype_evolving_no_base.json` |
| DPE EMA | `weather_ny` | 0.6383 | 0.6193 | -0.0189 | `alpha=0.25, T=0.5, mom=0.9` | 148 | `dpe_dual_prototype_evolving_no_base.json` |
| DPE EMA | `weather_sf` | 0.6267 | 0.4986 | -0.1281 | `alpha=1.0, T=0.05, mom=0.9` | 87 | `dpe_dual_prototype_evolving_no_base.json` |
| DPE EMA | `weather_hs` | 0.6039 | 0.6195 | 0.0156 | `alpha=0.25, T=0.1, mom=0.95` | 222 | `dpe_dual_prototype_evolving_no_base.json` |
| DPE EMA | `healthcare_mortality` | 0.6698 | 0.6577 | -0.0121 | `alpha=0.25, T=0.05, mom=0.9` | 23 | `dpe_dual_prototype_evolving_no_base.json` |
| DPE EMA | `healthcare_positive` | 0.8762 | 0.8414 | -0.0347 | `alpha=0.25, T=0.05, mom=0.9` | 35 | `dpe_dual_prototype_evolving_no_base.json` |
| DPE EMA + in-context | `finance_sp500` | 0.3259 | 0.3074 | -0.0186 | `alpha=1.0, T=0.05, mom=0.9` | 131 | `dpe_released_incontext_no_base.json` |
| DPE EMA + in-context | `finance_nikkei` | 0.3297 | 0.3884 | 0.0586 | `alpha=0.25, T=0.5, mom=0.99` | 17 | `dpe_released_incontext_no_base.json` |
| DPE EMA + in-context | `weather_ny` | 0.6383 | 0.6595 | 0.0212 | `alpha=0.25, T=0.5, mom=0.9` | 148 | `dpe_released_incontext_no_base.json` |
| DPE EMA + in-context | `weather_sf` | 0.6267 | 0.5608 | -0.0659 | `alpha=1.0, T=0.05, mom=0.9` | 87 | `dpe_released_incontext_no_base.json` |
| DPE EMA + in-context | `weather_hs` | 0.6039 | 0.6004 | -0.0035 | `alpha=0.25, T=0.1, mom=0.95` | 222 | `dpe_released_incontext_no_base.json` |
| DPE EMA + in-context | `healthcare_mortality` | 0.6698 | 0.7086 | 0.0389 | `alpha=0.25, T=0.05, mom=0.9` | 23 | `dpe_released_incontext_no_base.json` |
| DPE EMA + in-context | `healthcare_positive` | 0.8762 | 0.8645 | -0.0117 | `alpha=0.25, T=0.05, mom=0.9` | 35 | `dpe_released_incontext_no_base.json` |
| DPE-strict | `finance_sp500` | 0.3259 | 0.2995 | -0.0264 | `T=0.1, q=3, residual_steps=1` | 29 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `finance_nikkei` | 0.3297 | 0.1707 | -0.1590 | `T=0.1, q=3, residual_steps=1` | 24 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `weather_ny` | 0.6383 | 0.4777 | -0.1606 | `T=0.1, q=3, residual_steps=1` | 27 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `weather_sf` | 0.6267 | 0.5586 | -0.0680 | `T=0.1, q=3, residual_steps=1` | 26 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `weather_hs` | 0.6039 | 0.5768 | -0.0271 | `T=0.1, q=3, residual_steps=1` | 29 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `healthcare_mortality` | 0.6698 | 0.5469 | -0.1229 | `T=0.1, q=3, residual_steps=1` | 28 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict | `healthcare_positive` | 0.8762 | 0.8246 | -0.0516 | `T=0.1, q=3, residual_steps=1` | 24 | `dpe_strict_paper_adapted_no_base.json` |
| DPE-strict + in-context | `finance_sp500` | 0.3259 | 0.2908 | -0.0351 | `T=0.1, q=3, residual_steps=1` | 29 | `dpe_strict_released_incontext_no_base.json` |
| DPE-strict + in-context | `finance_nikkei` | 0.3297 | 0.2550 | -0.0747 | `T=0.1, q=3, residual_steps=1` | 24 | `dpe_strict_released_incontext_no_base.json` |
| DPE-strict + in-context | `weather_ny` | 0.6383 | 0.6113 | -0.0269 | `T=0.1, q=3, residual_steps=1` | 27 | `dpe_strict_released_incontext_no_base.json` |
| DPE-strict + in-context | `weather_sf` | 0.6267 | 0.6239 | -0.0027 | `T=0.1, q=3, residual_steps=1` | 26 | `dpe_strict_released_incontext_no_base.json` |
| DPE-strict + in-context | `weather_hs` | 0.6039 | 0.6054 | 0.0015 | `T=0.1, q=3, residual_steps=1` | 29 | `dpe_strict_released_incontext_no_base.json` |
| DPE-strict + in-context | `healthcare_mortality` | 0.6698 | 0.5669 | -0.1029 | `T=0.1, q=3, residual_steps=1` | 28 | `dpe_strict_released_incontext_no_base.json` |
| DPE-strict + in-context | `healthcare_positive` | 0.8762 | 0.8477 | -0.0285 | `T=0.1, q=3, residual_steps=1` | 24 | `dpe_strict_released_incontext_no_base.json` |

## 相关文件

- `experiments/time_series_multimodal_tta/EXPERIMENT_PLAN.md`
- `experiments/time_series_multimodal_tta/ARCHITECTURE_AND_TTA_BASELINES.md`
- `experiments/time_series_multimodal_tta/src/fnspid/ttt_structured_only.py`
- `artifacts/reproduction/dpe/`
