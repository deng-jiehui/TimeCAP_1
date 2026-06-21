# TTCA Direction Diagnostics

记录日期：2026-06-12

本文档记录 Test-Time Collaboration Adaptation（TTCA）方向的诊断实验：adaptation target 不再是 encoder 参数或 LLM prompt，而是 frozen encoder 与 frozen LLM 之间的 test-time collaboration policy。本文档只放 diagnostic 结果，正式 baseline 协议仍在 `ARCHITECTURE_AND_TTA_BASELINES.md`，剩余 baseline 复现计划在 `REMAINING_TTA_PAPER_REPRODUCTION_PLAN.md`。

## 口径

- encoder expert = `MyStructuredModel + static evidence-context adapter`（统一 BaseF1 口径）。
- LLM expert = released TimeCAP in-context predictions，只覆盖 test split。
- 本文档所有 oracle/diagnostic run 都不进 `*_static_evctx_base.json` 正式结果表。
- oracle run 读取 test label 来构造上界，输出 JSON 已标记 `deployable = false`、`uses_test_labels_for_oracle = true`。它只能作为 motivation/上界分析引用，不能作为方法结果报告。
- LODO run 不读 target test label（`uses_target_test_labels_for_router_training_or_selection = false`），但读 source datasets 的 test labels，因此也不是最终 TTCA 协议，只检验 reliability 信号的跨域可学习性。
- 除非显式标注 `pooled`，所有跨数据集汇总使用 `dataset_average`（unweighted = 七数据集等权，weighted = 按样本数加权）。oracle summary 的 `overall` 字段把异构数据集的 label id 混在一起 pool，不用于跨数据集结论。

## 1. Oracle Router Diagnostic

零 API 成本：直接用现有 static-base encoder 输出和 released in-context LLM predictions 评估 frozen experts 之间的协作空间。命令使用 `TimeCAP38` 环境：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_collaboration_router_oracle.py --device auto --run_name oracle_router_7ds_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/collaboration_router_oracle/oracle_router_7ds_static_base_released_incontext/
```

主要文件：`summary.json`、`samples.jsonl`、`core_table.csv`、`core_table.md`。

### 上界结果

七数据集 unweighted macro-F1 从 best single expert 的 `0.6581` 提升到 oracle router 的 `0.7867`，oracle gap 为 `+0.1286`。按样本加权时从 `0.5996` 提升到 `0.7581`，gap 为 `+0.1585`。

逐数据集 oracle gap：

| dataset | encoder F1 | LLM F1 | best single F1 | oracle F1 | gap | conflict ratio | enc-only correct | llm-only correct | both wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| finance_sp500 | 0.3944 | 0.3410 | 0.3944 | 0.5270 | +0.1326 | 0.3117 | 26 | 38 | 60 |
| finance_nikkei | 0.4820 | 0.4014 | 0.4820 | 0.6455 | +0.1636 | 0.4291 | 49 | 43 | 59 |
| weather_ny | 0.6387 | 0.6412 | 0.6412 | 0.7809 | +0.1396 | 0.2527 | 45 | 50 | 60 |
| weather_sf | 0.5982 | 0.6256 | 0.6256 | 0.8414 | +0.2158 | 0.4096 | 62 | 92 | 51 |
| weather_hs | 0.6039 | 0.5779 | 0.6039 | 0.7912 | +0.1874 | 0.3803 | 76 | 67 | 66 |
| healthcare_positive | 0.9128 | 0.9076 | 0.9128 | 0.9742 | +0.0614 | 0.1176 | 5 | 5 | 2 |
| healthcare_mortality | 0.7219 | 0.9467 | 0.9467 | 0.9467 | +0.0000 | 0.1600 | 0 | 12 | 2 |

### 重要 caveat：二分类下 conflict oracle accuracy 是数学必然

五个二分类数据集（weather×3、healthcare×2）上 `conflict_oracle_acc` 恒等于 `1.0000`：二分类中两个 expert 冲突时必有一方正确，oracle 在 conflict 上不可能错。只有三分类 finance 上 conflict oracle acc 是非平凡的（sp500 `0.8312`、nikkei `0.8679`，存在两个 expert 都错的第三类）。

因此不能用 "conflict oracle accuracy 高" 来论证互补性，oracle gap 在二分类上近似是 conflict ratio 的直接函数。

### 真正的互补性证据

非平凡的证据是 `encoder_only_correct` 和 `llm_only_correct` 同时非零且量级相当（见上表）。例如 weather_sf 上 62 个样本只有 encoder 对、92 个样本只有 LLM 对——任何 single expert 都必然丢掉另一侧的样本，且没有一侧可以被忽略。唯一的例外是 healthcare_mortality：`encoder_only_correct = 0`，LLM 严格支配 encoder，所以 oracle gap 为 0。

conflict 切片的 per-dataset unweighted 均值：conflict encoder acc `0.3868`、conflict LLM acc `0.5702`（pooled 口径分别为 `0.4405` / `0.5142`，仅作参考）。

### 解读

- 主线值得继续：协作空间真实存在，且来自双向互补，不是单向修正。
- healthcare_mortality 是重要反例：LLM 已经等于 oracle，TTCA 必须能学到 "直接信任 LLM、不要混合" 的区域。
- released in-context LLM predictions 只覆盖 test split，tune split 没有同等 LLM expert，所以不能直接用目标数据集 tune labels 训练 router。

## 2. Tune-Gate Smoke：LLM coverage 限制

脚本：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_collaboration_router_tune_gate.py
```

smoke run：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/collaboration_router_gate/smoke_tune_gate_weather_sf/
```

发现：released in-context LLM predictions 只覆盖 test split，tune split 的 LLM coverage 退化，tune-trained router 学不到切换信号，会选择不切换。结论：除非先为 tune split 生成同等 LLM predictions，否则 "用目标数据集 tune labels 训练 router" 的协议不成立。

附加风险：released predictions 来自 TimeCAP 作者的 API run。如果我们用自己的 API 为 tune split materialize TimeCAP-faithful predictions，tune 侧和 test 侧的 LLM expert 不是同一分布（70-sample probe 中 self-generated nearest 0.6714 vs released 0.6857）。router 在 self-generated tune predictions 上学到的 reliability 边界迁移到 released test predictions 上会有偏。如果走这条路，要么 test 侧也换成 self-generated predictions 保持一致，要么把分布差异作为显式 ablation 报告。

## 3. Leave-One-Dataset-Out Router Diagnostic

脚本：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_collaboration_router_lodo_gate.py
```

协议：held-out target 不读任何 target label，只用 source datasets 的 test labels 训练/选择 router，再在 target 上评估。这不是最终 TTCA 协议，只检验 reliability field 是否有跨域可学习性。

runs：

```text
all-domain:
runs_fnspid_structured/collaboration_router_lodo_gate/lodo_gate_7ds_static_base_released_incontext/

domain-only:
runs_fnspid_structured/collaboration_router_lodo_gate/lodo_gate_7ds_domain_static_base_released_incontext/

domain conservative (min_source_improvement=0.01):
runs_fnspid_structured/collaboration_router_lodo_gate/lodo_gate_7ds_domain_conservative001_static_base_released_incontext/

domain per-source-safe (require_per_source_non_degradation=true):
runs_fnspid_structured/collaboration_router_lodo_gate/lodo_gate_7ds_domain_per_source_safe_static_base_released_incontext/
```

### 基准口径说明

`best_single_f1` 是 per-dataset 用 target test label 事后挑出的更强 expert——它本身不可部署（部署时不知道哪个 expert 在 target 上更强）。可部署的对照是 `always-encoder` 和 `always-LLM`。三个口径都报告：

unweighted dataset_average（encoder `0.6217`、LLM `0.6345`、best single `0.6581`）：

| setting | selected F1 | vs always-enc | vs always-LLM | vs best single | switch rate |
|---|---:|---:|---:|---:|---:|
| all-domain LODO | 0.6171 | -0.0046 | -0.0174 | -0.0410 | 0.2203 |
| domain LODO | 0.6386 | +0.0169 | +0.0041 | -0.0195 | 0.1299 |
| domain conservative 0.01 | 0.6471 | +0.0254 | +0.0126 | -0.0110 | 0.1061 |
| domain per-source-safe | 0.6386 | +0.0169 | +0.0041 | -0.0195 | 0.1299 |

weighted-by-samples（encoder `0.5838`、LLM `0.5753`、best single `0.5996`）：

| setting | selected F1 | vs always-enc | vs always-LLM | vs best single | switch rate |
|---|---:|---:|---:|---:|---:|
| all-domain LODO | 0.5721 | -0.0117 | -0.0032 | -0.0275 | 0.2565 |
| domain LODO | 0.5932 | +0.0094 | +0.0179 | -0.0064 | 0.1442 |
| domain conservative 0.01 | 0.6014 | +0.0176 | +0.0261 | +0.0018 | 0.1212 |
| domain per-source-safe | 0.5932 | +0.0094 | +0.0179 | -0.0064 | 0.1442 |

### 结果解读

- 相对可部署基线，domain router 是正迁移：domain conservative 0.01 在两种加权下同时超过 always-encoder 和 always-LLM。原先 "source-trained router 也会负迁移" 的表述过强，负迁移只在两处成立：all-domain 粗暴共享 router（跨 finance/weather/healthcare 负迁移），以及以不可部署的 per-dataset best single 为基准时。
- 但 router 仍吃不满 best single 的 bar，且逐数据集不稳：风险集中在个别数据集（见下）。
- per-source-safe 约束与 plain domain LODO 结果完全相同：`require_per_source_non_degradation` 没有改变任何 router 选择，说明 "在每个 source 上都不退化" 这种约束对 target 安全性无效，source-side 约束不能替代 target-side gate。

逐数据集最有信息的现象（domain LODO）：

- weather_ny：`0.6412 -> 0.6683`，吃到约 `19.4%` oracle gap。
- weather_sf：`0.6256 -> 0.6421`，吃到约 `7.6%` oracle gap。
- finance_nikkei：conservative domain router `0.4820 -> 0.4879`，很小但正。
- finance_sp500：非保守 router 会伤害（margin_delta_gate `-0.0591`）；conservative 0.01 回退到 `encoder_only` 后不伤（delta 0）。
- weather_hs：domain router 仍小幅负迁移（`-0.0169`），说明同域 source validation 仍不足以保证 target 安全。
- healthcare_positive：router 选了 `llm_on_conflict`，conflict 上 5 correct / 5 harmful，delta `-0.0052`——conflict 切换五五开时正确动作是不动，这是 abstention 的又一证据。
- healthcare_mortality：best single（LLM）已等于 oracle，但 conservative 0.01 下 router 仍选了 `confidence_delta_gate`，delta `-0.1048`。这是最强的单点证据：`min_source_improvement` 在 source 上达标不代表 target 安全，target-side abstain/calibration 必须存在。

### 结论

- Oracle space 很大，但可部署 router 的难点不在 "有没有空间"，而在 "如何不伤害 target 中的个别数据集"——均值已经微正，方差才是问题。
- LLM 自己当 router 的 pilot（见 `CONFLICT_AWARE_LLM_TTA_PILOT.md`）显示会过度相信 encoder；LODO 显示 source-trained router 在 all-domain 共享和个别 target 上会负迁移，且 source-side 安全约束（per-source-safe、min_source_improvement）都不能保证 target 安全。因此 TTCA 的核心应是 reliability field + target-side abstention，而不是普通 supervised router。
- 最合理的主方法形态：target-side unsupervised conservative TTCA——默认使用 source/domain-chosen best single expert（或 encoder fallback），只在 target 流中满足高把握条件的 sparse conflict samples 上调用/采纳另一个专家。

## 修订后的 TTCA 实验流程

### 目标

下一阶段不再把 "训练一个 supervised router" 当主线。现有记录给出的判断是：

```text
oracle gap 大 -> collaboration policy 有空间
LODO 均值微正但逐数据集不稳 -> source-trained router 不够安全
tune LLM coverage 不成立 -> 不能直接用 target tune labels 训练 router
sparse-call + task-type threshold 已经稳定超过 best single 均值 -> 主线应转向两阶段 call/adopt policy
```

因此主实验改成 **target-side unsupervised conservative TTCA**：encoder 和 LLM 都冻结，只适应测试流里的协作策略；先用 source-calibrated encoder uncertainty threshold 决定是否调用 LLM，再只在 called samples 上用 source reliability field 决定是否采纳。当前第一版主协议候选是 `source-threshold uncertainty call gate + task-type precision threshold`，其中二分类阈值主协议固定为盈亏平衡点 `0.50`，多分类 finance 保持更保守阈值 `0.55`。

### Phase 0：锁定输入和禁止项

- Python 环境统一使用 `TimeCAP38`：

  ```text
  /disk/dengjiehui/conda/envs/TimeCAP38/bin/python
  ```

- encoder expert 固定为 `MyStructuredModel + static evidence-context adapter`，不更新参数，不接入 TDA/DPE cache 或 prototype。
- LLM expert 固定为 released TimeCAP in-context test predictions；没有新 API 时，不生成 tune-side LLM predictions。
- target test label 只允许用于 oracle 上界和最终评估，不能用于 router 训练、阈值选择、default expert 选择或预算选择。
- target test 样本本身也按流式不可预读处理：第 `t` 个样本的 call/adoption/guard 决策只能使用 source/val 信息、当前样本自身的无标签信号、以及 `1..t-1` 已到达 target 前缀的无标签记忆。任何需要完整 target test split 的排序、分位数、预测分布或 drift cap 都只能作为 batch replay diagnostic，不能进入主协议。
- `best_single_f1` 只作为不可部署分析线；可部署对照必须包含 `always-encoder` 和 `always-LLM`。

### Phase 1：冻结专家与 oracle 上界复核

每次换数据、换 encoder checkpoint 或换 released LLM 文件后，先跑 oracle diagnostic：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_collaboration_router_oracle.py --device auto --run_name oracle_router_7ds_static_base_released_incontext
```

这一步只回答两个问题：

- frozen encoder / frozen LLM 是否有互补空间。
- 哪些数据集必须学会 "不动"（尤其是 `healthcare_mortality`）。

输出仍只作为 motivation/upper bound，不进正式方法表。

### Phase 2：LODO 只作为 source prior 诊断

LODO run 继续保留，但定位降级为 diagnostic/source prior：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_collaboration_router_lodo_gate.py --device auto --source_group_mode domain --min_source_improvement 0.01 --run_name lodo_gate_7ds_domain_conservative001_static_base_released_incontext
```

LODO 可以提供两类信息：

- domain-level default expert prior，例如某个 domain 更适合先信任 encoder 还是 LLM。
- reliability feature 的候选排序，例如 entropy/margin bucket 是否有跨域信号。

但 LODO 不能作为最终 TTCA 主方法，因为 source-side improvement 和 per-source-safe 都不能保证 target 安全。

### Phase 3：从 sparse adoption 过渡到 sparse LLM-call

当前 TTCA 主流程分两层，不能混在一起写：

```text
sparse adoption diagnostic:
  released LLM predictions 已经覆盖全 test
  -> 在 conflict 样本上决定是否采纳 LLM

sparse LLM-call diagnostic:
  先只用 encoder/source coarse calibration 决定是否调用 LLM
  -> 只在 called samples 上读取 released LLM prediction
  -> 再决定是否采纳 LLM
```

第一层回答“协作策略有没有可学空间”，第二层才接近论文主张里的 “LLM is an on-demand test-time consultant”。两者都不读 target label 做选择，target label 只用于最终评估。

sparse adoption runner：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_gate.py
```

sparse LLM-call runner：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py
```

部署/诊断协议：

- default expert 在看 target label 前确定，报告两个版本：`encoder_default` 和 `domain_prior_default`。
- adoption diagnostic 的 candidate set 只允许来自 default expert 与另一 expert 冲突的样本；agreement 样本直接 abstain。
- sparse-call diagnostic 的 first-stage call gate 不能看目标样本的 LLM label，只能用 encoder-side target signals 和 source coarse calibration。
- 对每个样本/候选计算无标签 risk score。第一版只用现成信号：
  - encoder entropy / top-1 probability / margin。
  - source-domain calibration table 对当前 entropy/margin bucket 的历史 switch precision/gain。
  - adoption 阶段可以使用 encoder/LLM agreement bit、conflict label pair；call 阶段不能使用它们。
  - target stream 的 recent memory consistency。
  - 如果 released LLM 文件没有置信度或 self-consistency，就不要把它们写成默认特征。
- adoption diagnostic 按 conflict coverage 做 budget：`0% / 5% / 10% / 20% / 50% / 100%`。
- sparse-call diagnostic 按 source-calibrated nominal all-sample call budget 做横轴：`5% / 10% / 20% / 30% / 50% / 100%`；target 上报告 realized call rate，不再用 target top-k 强制等于名义预算。
- adoption threshold 是预注册超参，不用 target label 选择。当前主设置与 robustness grid：
  - global precision threshold：`0.55 / 0.60`。
  - task-type main threshold：`binary:multi = 0.50:0.55`。
  - robustness threshold：`0.45:0.55 / 0.45:0.60 / 0.50:0.60`。
  - full-batch JS drift cap：当前实现需要完整 target test split 的默认/采纳后预测分布，只能作为 replay distribution diagnostic，不能作为主协议或默认 guard。
  - 名字里带 `stream_js_guard` 的当前实现也必须逐行审计；只要 drift 计算仍调用完整 target `arrays` 的预测分布，它同样属于 replay diagnostic，而不是合法 streaming guard。
- budget 是实验横轴，不用 target label 选择单个最佳 budget；主表固定报告 nominal `30%` 和 `50%` 两个点及 realized call rate，附表给完整 curve，不主张单点最优。

最终评估指标：

- macro-F1、accuracy、AUROC（若当前任务已有 AUROC 口径）。
- delta vs `always-encoder`、`always-LLM`、不可部署 `best_single`。
- call rate、called-conflict rate、switch rate、correct switches、harmful switches。
- oracle gap capture。
- 每个数据集单独报告，另给 unweighted dataset average 和 weighted-by-samples。

### Phase 4：risk-coverage 曲线与安全性检查

每个数据集必须输出 risk/call-coverage 表：

```text
budget, called_rate, called_conflict_rate, selected_f1,
delta_vs_encoder, delta_vs_llm, delta_vs_best_single,
switch_rate, correct_switches, harmful_switches, oracle_gap_capture
```

必须额外检查：

- `healthcare_mortality`：LLM 是 best single/oracle；encoder-default sparse-call 必须能采纳所有高可靠 LLM conflict，LLM-default ablation 则应保持不做反向伤害。不能为了均值剔除它。
- `healthcare_positive`：conflict correct/harmful 五五开时，abstain 应优于积极切换。
- `weather_sf`：大量 `rain -> not rain` 切换会造成预测分布塌缩；实验结束后可以报告 full-batch JS drift 作为诊断指标，但任何实际 guard 必须是只看历史前缀的 causal class-balance / drift memory。
- finance 三分类：不能把二分类 conflict oracle accuracy 当证据，重点看 `encoder_only_correct` / `llm_only_correct`。

### Phase 5：task-type reliability field 作为第一版主方法

当前最稳的可部署诊断不是统一 threshold，而是非常轻量的 task-type reliability field：

```text
call gate:
  source-calibrated uncertainty threshold,
  nominal all-sample call budget = 30% / 50%,
  report realized target call rate

adoption gate:
  if binary task: source_precision >= 0.50
  if multi-class task: source_precision >= 0.55
```

这里的 task type 来自 label space 维度，不读 target label；阈值对不用 target test label 挑选。`0.50` 是二分类 conflict 的采纳盈亏平衡点；`0.45` 只作为 smoothing robustness，不作为主协议。三分类 finance 中两个 expert 可能同时错到第三类，所以保守阈值更安全。

正式 runner：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py --device auto --source_group_mode domain --call_gate_modes source_threshold --call_scorers uncertainty --call_budgets 0.30,0.50,1.00 --precision_thresholds '' --task_type_thresholds 0.50:0.55 --include_adoption_ablations --run_name ttca_sparse_call_gate_7ds_streaming_source_threshold_locked_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_streaming_source_threshold_locked_static_base_released_incontext/
```

### Phase 6：shared memory 作为第二版

第一版 task-type sparse-call gate 跑通后，再加 shared memory ablation。memory 只能改变 call/adoption score 或 distribution guard，不能改 encoder logits、LLM label 或 prompt：

- 记住最近窗口内的 agreement/conflict ratio。
- 记住 router decision 和 chosen label 分布。
- 记住 encoder entropy bucket 与 LLM label 的局部稳定性。
- 记住历史前缀上的 selected prediction distribution，并用 causal JS/class-balance guard 阻止单向 label collapse。
- 只用当前样本之前的 target 流信息，不能读未来样本、完整 test split 统计或 label。

报告：

```text
sparse_call_no_memory
sparse_call_with_distribution_guard
sparse_call_with_stream_memory
```

### Phase 7：tune-side supervised router 暂停

在以下条件满足前，不再把 tune-label supervised router 放进主流程：

- tune split 有与 test split 同分布的 in-context LLM predictions。
- 如果 tune 用 self-generated LLM predictions，test 也必须统一换成 self-generated，或把 self-generated vs released distribution mismatch 写成独立 ablation。

否则 tune-gate 只保留为 coverage limitation 的反例，不再继续投入。

## 4. Target-Side Sparse Gate Diagnostic

脚本：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_gate.py
```

主 run：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_gate.py --device auto --source_group_mode domain --default_modes encoder,domain_prior --scorers source_gain,source_gain_x_uncertainty,uncertainty --budgets 0,0.05,0.10,0.20 --run_name ttca_sparse_gate_7ds_domain_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_gate/ttca_sparse_gate_7ds_domain_static_base_released_incontext/
```

扩展 budget curve：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_gate/ttca_sparse_gate_7ds_domain_budgetcurve_static_base_released_incontext/
```

协议：

- frozen encoder = static-base encoder expert。
- frozen LLM = released TimeCAP in-context test predictions。
- `source_group_mode=domain`，只用同域 source datasets 的 test labels 建 source calibration 和 domain prior。
- target test labels 不参与 default expert、score、budget、threshold 选择，只用于最后评估。
- 因为 released LLM predictions 已经覆盖 test split，这一步是 switch/adoption budget diagnostic，不是严格 pre-call API budget 实验。

### 主结果

七数据集 unweighted baseline：always-encoder `0.6217`，always-LLM `0.6345`，不可部署 best single `0.6581`，oracle `0.7867`。

最有信息的 policy：

| policy | budget | defaults | unweighted F1 | vs encoder | vs LLM | vs best single | switch rate | correct / harmful |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| encoder + source_gain_x_uncertainty | 10% | encoder 7 | 0.6355 | +0.0138 | +0.0010 | -0.0226 | 0.0321 | 7.29 / 1.57 |
| encoder + source_gain_x_uncertainty | 20% | encoder 7 | 0.6380 | +0.0163 | +0.0035 | -0.0201 | 0.0611 | 12.57 / 3.86 |
| domain_prior + uncertainty | 20% | encoder 4, LLM 3 | 0.6398 | +0.0181 | +0.0053 | -0.0183 | 0.0611 | 11.86 / 4.43 |
| domain_prior + uncertainty | 50% | encoder 4, LLM 3 | 0.6500 | +0.0283 | +0.0155 | -0.0081 | 0.1479 | 26.14 / 14.71 |

weighted-by-samples 下，`domain_prior + uncertainty + 50%` 为 `0.6042`，超过 weighted best single `0.5996`，但这个 50% budget 已经不够 sparse，只能作为 curve 证据，不宜直接当主方法点。

### Threshold Gate 与 Full-Batch Distribution Diagnostic

进一步跑 source precision threshold + JS drift cap sweep。注意：这里的 JS cap 使用完整 target test split 的默认预测分布和采纳后预测分布来截断 switch，因此违反当前 no-peeking streaming 主协议，只能作为 batch replay diagnostic，用来定位 label-collapse 风险，不能作为可部署方法或主结果。

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_gate.py --device auto --source_group_mode domain --default_modes encoder --scorers '' --budgets '' --gain_thresholds 0.2,0.4 --precision_thresholds 0.55,0.6,0.65 --js_drift_caps 0.0125,0.015,0.0175,0.02,0.0225,0.025,0.03 --run_name ttca_sparse_gate_7ds_js_cap_sweep_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_gate/ttca_sparse_gate_7ds_js_cap_sweep_static_base_released_incontext/
```

关键结果：

| policy | unweighted F1 | weighted F1 | vs best single | vs encoder | vs LLM | switch rate | JS drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| precision>=0.55 | 0.6526 | 0.5979 | -0.0055 | +0.0309 | +0.0181 | 0.1394 | 0.0144 |
| precision>=0.55 + JS cap 0.0175 | 0.6593 | 0.6079 | +0.0012 | +0.0376 | +0.0248 | 0.1207 | 0.0086 |
| precision>=0.55 + JS cap 0.0200 | 0.6606 | 0.6098 | +0.0025 | +0.0389 | +0.0261 | 0.1223 | 0.0089 |
| precision>=0.55 + JS cap 0.0225 | 0.6610 | 0.6103 | +0.0029 | +0.0393 | +0.0265 | 0.1238 | 0.0093 |
| precision>=0.60 + JS cap 0.0225 | 0.6583 | 0.6065 | +0.0002 | +0.0366 | +0.0238 | 0.1114 | 0.0080 |

解释：

- `source_precision>=0.55` 已经接近不可部署 best single，但 weather_sf 会被大量单向 `rain -> not rain` 切换拖垮。
- `weather_sf` uncapped 时 switch `117` 个，F1 `0.5779`，JS drift `0.0577`；加 full-batch `JS cap=0.0200` 后 switch 降到 `72` 个，F1 升到 `0.6340`。这个结果只能说明过量单向切换是主要病灶，不能作为合法主方法收益引用。
- `JS cap=0.0175-0.0250` 是一个离线诊断平台，不是可直接采用的默认 guard 候选。若要把分布约束升格为主协议，必须实现只看历史前缀的 causal guard，并用 source/val 预先锁定阈值。
- 这给 shared memory 一个非常明确的任务：不是改 encoder 或 prompt，而是在测试流中只基于历史前缀记住 selected prediction distribution，阻止协作策略把预测分布推向单一 label。

### 解读

- sparse gate v1 已经超过两个可部署 single expert 的七数据集均值：best 20% sparse policy 为 `0.6398`，高于 always-encoder `0.6217` 和 always-LLM `0.6345`。
- 它仍没有稳定超过不可部署 best single：20% budget 距 best single 还差 `-0.0183`，50% budget 才接近 `-0.0081`。
- `source_gain` 和 `source_gain_x_uncertainty` 在 10/20% budget 上更安全，harmful switches 少；纯 `uncertainty` 在高 budget 上 F1 更高，但 harmful switches 增长也更快。
- domain prior 本身仍不安全：`healthcare_mortality` 的 source prior 从 `healthcare_positive` 选择 encoder，但 target 上 LLM 严格支配 encoder。20% budget 只能把 F1 从 `0.7219` 拉到 `0.7764`，100% 切换才等于 LLM/best single `0.9467`。
- `healthcare_positive` 和 `weather_hs` 说明另一种情况：default expert 选成 LLM 时，增加 budget 能逐步接近或超过 best single，但 100% 又退化成 always-encoder。因此单一固定大 budget 不是答案。

### 下一步改法

下一版 TTCA 不应该只调 scorer，而应该加一个 target-side default-prior confidence / abstention 层：

- 如果 source prior margin 很小，例如 `healthcare_mortality` 的同域 source margin 只有 `-0.0052`，不要相信 source prior；进入 target-side default calibration。
- 用 target stream 的 conflict direction、encoder entropy distribution、LLM label stability 判断 default expert 是否可能选错。
- 对 default 可能错的 dataset，允许从 sparse adoption 切到 higher coverage adoption；对 default 较稳的数据集保持 10/20% sparse budget。
- shared memory 的第一版重点服务于 default correction，而不是只微调 sample score。

## 5. Sparse LLM-Call Gate Diagnostic

脚本：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py
```

主 run：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py --device auto --source_group_mode domain --call_scorers uncertainty,coarse_gain_x_uncertainty,coarse_precision_x_uncertainty --call_budgets 0.05,0.10,0.20,0.30,0.50,1.00 --precision_thresholds 0.55,0.60 --js_drift_caps 0.02,0.0225 --run_name ttca_sparse_call_gate_7ds_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_static_base_released_incontext/
```

协议：

- first-stage call gate 不看目标样本的 LLM label，也不看 target label；只用 encoder uncertainty 与 source coarse calibration。
- second-stage adoption gate 只在 called samples 上读取 released LLM prediction，并用 source precision/gain 判断是否采纳。
- 因为 released LLM predictions 已经覆盖 test split，这仍是 replay diagnostic，不是新 API run；但它比 adoption-only 更接近真实 sparse calling。

call budget curve（`uncertainty + precision>=0.55`）：

| call budget | actual call rate | switch rate | unweighted F1 | weighted F1 | vs best single | correct / harmful |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0.053 | 0.020 | 0.6332 | 0.5940 | -0.0249 | 3.86 / 0.57 |
| 10% | 0.103 | 0.034 | 0.6402 | 0.5959 | -0.0179 | 5.57 / 1.29 |
| 20% | 0.202 | 0.058 | 0.6473 | 0.6029 | -0.0108 | 10.00 / 2.71 |
| 30% | 0.303 | 0.074 | 0.6552 | 0.6068 | -0.0029 | 12.57 / 3.71 |
| 50% | 0.502 | 0.102 | 0.6680 | 0.6149 | +0.0099 | 18.71 / 5.57 |
| 100% | 1.000 | 0.139 | 0.6526 | 0.5979 | -0.0055 | 25.43 / 11.43 |

global-threshold 最强 policy：

```text
uncertainty call budget 50%
+ source_precision>=0.55 adoption
```

它在七数据集上达到 unweighted `0.6680`、weighted `0.6149`，同时超过 always-encoder、always-LLM 和不可部署 best single 的七数据集均值。关键是：50% call 比 100% call 更好，说明“少调用但更会协作”不是成本换性能的简单折中，而是能减少 harmful adoption 的有效正则。

逐数据集（50% call, precision>=0.55）：

| dataset | selected F1 | vs best single | vs encoder | called | switches | correct / harmful |
|---|---:|---:|---:|---:|---:|---:|
| finance_sp500 | 0.3967 | +0.0023 | +0.0023 | 124/247 | 6 | 5 / 1 |
| finance_nikkei | 0.4896 | +0.0077 | +0.0077 | 124/247 | 29 | 15 / 6 |
| weather_ny | 0.6756 | +0.0344 | +0.0369 | 188/376 | 43 | 34 / 9 |
| weather_sf | 0.6473 | +0.0217 | +0.0491 | 188/376 | 42 | 34 / 8 |
| weather_hs | 0.6146 | +0.0107 | +0.0107 | 188/376 | 39 | 27 / 12 |
| healthcare_positive | 0.9351 | +0.0223 | +0.0223 | 43/85 | 8 | 5 / 3 |
| healthcare_mortality | 0.9169 | -0.0298 | +0.1950 | 38/75 | 11 | 11 / 0 |

global-threshold 结论：

- sparse-call gate 比 adoption-only 更像 TTCA 主方法：它先决定是否需要 LLM，再决定是否采纳 LLM。
- 50% call budget 是当前最强固定点；30% call 已接近 best single，但仍略低。论文主表可报告 30%/50% 两个预注册点，附表给完整 curve。
- `healthcare_mortality` 仍是主要 gap：encoder default 下 50% call 只采纳 11/12 个 LLM-correct conflict，F1 `0.9169`，仍低于 always-LLM/best `0.9467`。下一步需要 default correction 或 LLM-default branch。
- full-batch JS cap 在 50% call 下未触发，因为 call gate 已经避免了 weather_sf 的大规模 label collapse；这只能作为离线诊断结论。主协议仍不能使用任何完整 target test split 的分布统计。

### Streaming Source-Threshold 主协议：当前主证据

上面的 locked-main/top-k 结果暴露了一个协议问题：`select_top_k` 需要先看到完整 target split 的 uncertainty 排序，因此只能算 batch replay diagnostic。2026-06-12 已改成 source-calibrated fixed threshold：用 source-domain uncertainty 分布取名义预算对应的分位阈值，target 流逐样本比较；target 端不再强制 top-k，所以必须报告 realized call rate。

主 run：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py --device auto --source_group_mode domain --call_gate_modes source_threshold --call_scorers uncertainty --call_budgets 0.30,0.50,1.00 --precision_thresholds '' --task_type_thresholds 0.50:0.55 --include_adoption_ablations --run_name ttca_sparse_call_gate_7ds_streaming_source_threshold_locked_static_base_released_incontext
```

curve run：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py --device auto --source_group_mode domain --call_gate_modes source_threshold --call_scorers uncertainty --call_budgets 0.05,0.10,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,1.00 --precision_thresholds '' --task_type_thresholds 0.50:0.55 --include_adoption_ablations --run_name ttca_sparse_call_gate_7ds_streaming_source_threshold_curve_static_base_released_incontext
```

整理后的 artifacts：

```text
experiments/time_series_multimodal_tta/artifacts/ttca_streaming_source_threshold/
```

审计字段：

```text
uses_transductive_target_call_ranking = false
supports_streaming_target_call_decisions = true
uses_target_test_labels_for_router_training_or_selection = false
uses_source_test_labels_for_calibration = true
```

`uses_source_test_labels_for_calibration=true` 是 released in-context LLM prediction 只覆盖 test split 带来的 diagnostic 妥协，写论文时必须显式声明。target labels 仍只用于最后 evaluation，不用于 router/budget/threshold 选择。

当前主协议：

```text
call gate = source-calibrated fixed threshold on encoder uncertainty
nominal call budgets = 30% / 50% / 100%, report realized call rate
adoption gate = task-type source precision threshold
binary threshold = 0.50
multi-class threshold = 0.55
adoption ablation = called conflict adopt, no source precision gate
```

`0.50:0.55` 现在作为主阈值：二分类 conflict 中 `0.50` 是采纳 LLM 的盈亏平衡点；`0.45` 降级为 smoothing/robustness point，不再写成默认主协议。

七数据集 unweighted 主表：

| method | deployable | target-label-free selection | nominal budget | realized call_rate | switch_rate | F1 | delta vs best single | correct / harmful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Encoder only | true | true |  | 0.0000 | 0.0000 | 0.6217 | -0.0364 |  |
| LLM only replay | false* | true | 1.00 | 1.0000 |  | 0.6345 | -0.0236 |  |
| Best single expert | false | false |  |  |  | 0.6581 | +0.0000 |  |
| Oracle router upper bound | false | false |  |  |  | 0.7867 | +0.1286 |  |
| Streaming TTCA source-threshold 30% | true | true | 0.30 | 0.3469 | 0.0810 | 0.6728 | +0.0147 | 14.71 / 3.71 |
| Streaming TTCA source-threshold 50% | true | true | 0.50 | 0.5272 | 0.1123 | 0.6655 | +0.0074 | 20.43 / 7.86 |
| Streaming TTCA source-threshold 100% | true | true | 1.00 | 0.9845 | 0.1546 | 0.6537 | -0.0044 | 28.57 / 13.43 |
| Ablation: called conflict adopt 30% | true | true | 0.30 | 0.3469 | 0.1303 | 0.6666 | +0.0085 | 22.00 / 9.14 |
| Ablation: called conflict adopt 50% | true | true | 0.50 | 0.5272 | 0.1919 | 0.6537 | -0.0044 | 30.43 / 18.71 |
| Ablation: called conflict adopt 100% | true | true | 1.00 | 0.9845 | 0.2920 | 0.6352 | -0.0229 | 43.57 / 37.00 |

source-threshold curve：

| nominal budget | realized call_rate | called_conflict_rate | switch_rate | unweighted F1 | weighted F1 | delta vs best single | correct / harmful | called-conflict ablation F1 | ablation delta vs gated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.0762 | 0.1797 | 0.0240 | 0.6444 | 0.5975 | -0.0137 | 4.29 / 0.43 | 0.6427 | -0.0017 |
| 0.10 | 0.1154 | 0.2510 | 0.0346 | 0.6505 | 0.6021 | -0.0076 | 6.57 / 1.00 | 0.6493 | -0.0011 |
| 0.20 | 0.2379 | 0.4059 | 0.0604 | 0.6685 | 0.6116 | +0.0104 | 10.71 / 2.29 | 0.6614 | -0.0072 |
| 0.25 | 0.2808 | 0.4523 | 0.0717 | 0.6734 | 0.6165 | +0.0153 | 13.29 / 2.86 | 0.6671 | -0.0063 |
| 0.30 | 0.3469 | 0.4936 | 0.0810 | 0.6728 | 0.6159 | +0.0147 | 14.71 / 3.71 | 0.6666 | -0.0062 |
| 0.35 | 0.3848 | 0.5193 | 0.0875 | 0.6703 | 0.6120 | +0.0122 | 15.71 / 4.86 | 0.6640 | -0.0063 |
| 0.40 | 0.4300 | 0.5855 | 0.0976 | 0.6677 | 0.6105 | +0.0096 | 17.57 / 6.00 | 0.6592 | -0.0085 |
| 0.45 | 0.4816 | 0.6296 | 0.1052 | 0.6652 | 0.6065 | +0.0071 | 18.86 / 7.14 | 0.6569 | -0.0083 |
| 0.50 | 0.5272 | 0.6683 | 0.1123 | 0.6655 | 0.6065 | +0.0074 | 20.43 / 7.86 | 0.6537 | -0.0118 |
| 0.55 | 0.5591 | 0.6959 | 0.1167 | 0.6641 | 0.6042 | +0.0060 | 21.29 / 8.57 | 0.6505 | -0.0136 |
| 0.60 | 0.5904 | 0.7318 | 0.1224 | 0.6640 | 0.6040 | +0.0059 | 22.71 / 9.29 | 0.6480 | -0.0160 |
| 0.65 | 0.6298 | 0.7848 | 0.1320 | 0.6586 | 0.5993 | +0.0005 | 24.29 / 10.71 | 0.6426 | -0.0159 |
| 0.70 | 0.6559 | 0.8080 | 0.1370 | 0.6578 | 0.5981 | -0.0003 | 25.43 / 11.43 | 0.6404 | -0.0174 |
| 0.75 | 0.7029 | 0.8427 | 0.1415 | 0.6605 | 0.6021 | +0.0024 | 27.00 / 11.57 | 0.6410 | -0.0195 |
| 1.00 | 0.9845 | 0.9937 | 0.1546 | 0.6537 | 0.5946 | -0.0044 | 28.57 / 13.43 | 0.6352 | -0.0185 |

sample-level bootstrap CI（2000 draws, same run artifacts）：

| policy | unweighted F1 | weighted F1 | unweighted Acc | weighted Acc | unweighted AUROC | weighted AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| main 30% | 0.6728 [0.6477, 0.6944] | 0.6159 [0.5912, 0.6382] | 0.7515 [0.7330, 0.7715] | 0.7026 [0.6824, 0.7239] | 0.7570 [0.7318, 0.7799] | 0.7048 [0.6750, 0.7318] |
| main 50% | 0.6655 [0.6397, 0.6876] | 0.6065 [0.5808, 0.6291] | 0.7562 [0.7371, 0.7759] | 0.7088 [0.6874, 0.7301] | 0.7310 [0.7049, 0.7557] | 0.6716 [0.6413, 0.7007] |
| uncertainty-only 30% | 0.6444 [0.6185, 0.6678] | 0.6030 [0.5805, 0.6243] | 0.7408 [0.7202, 0.7617] | 0.7003 [0.6807, 0.7200] | 0.7546 [0.7319, 0.7758] | 0.7012 [0.6734, 0.7277] |
| uncertainty-only 50% | 0.6421 [0.6158, 0.6651] | 0.5946 [0.5710, 0.6161] | 0.7450 [0.7244, 0.7644] | 0.7003 [0.6790, 0.7200] | 0.7358 [0.7130, 0.7570] | 0.6728 [0.6446, 0.7005] |

逐数据集（source-threshold, task-type `0.50:0.55`）：

| dataset | encoder F1 | LLM F1 | best single | oracle | TTCA 30 F1 | TTCA 30 call | TTCA 50 F1 | TTCA 50 call | TTCA 100 F1 | ablate 50 F1 | TTCA 50 delta | TTCA 50 correct / harmful | threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| finance_sp500 | 0.3944 | 0.3410 | 0.3944 | 0.5270 | 0.3944 | 0.3401 | 0.3946 | 0.4130 | 0.3967 | 0.3325 | +0.0001 | 4 / 1 | 0.55 |
| finance_nikkei | 0.4820 | 0.4014 | 0.4820 | 0.6455 | 0.4758 | 0.2429 | 0.4881 | 0.6478 | 0.4715 | 0.4647 | +0.0061 | 17 / 7 | 0.55 |
| weather_ny | 0.6387 | 0.6412 | 0.6412 | 0.7809 | 0.6666 | 0.2048 | 0.6689 | 0.3803 | 0.6715 | 0.6641 | +0.0277 | 25 / 6 | 0.50 |
| weather_sf | 0.5982 | 0.6256 | 0.6256 | 0.8414 | 0.6590 | 0.7261 | 0.6099 | 0.8963 | 0.5779 | 0.6503 | -0.0157 | 67 / 34 | 0.50 |
| weather_hs | 0.6039 | 0.5779 | 0.6039 | 0.7912 | 0.6184 | 0.1064 | 0.6154 | 0.2128 | 0.6043 | 0.5827 | +0.0115 | 14 / 5 | 0.50 |
| healthcare_positive | 0.9128 | 0.9076 | 0.9128 | 0.9742 | 0.9485 | 0.1412 | 0.9351 | 0.2471 | 0.9076 | 0.9351 | +0.0223 | 4 / 2 | 0.50 |
| healthcare_mortality | 0.7219 | 0.9467 | 0.9467 | 0.9467 | 0.9467 | 0.6667 | 0.9467 | 0.8933 | 0.9467 | 0.9467 | +0.0000 | 12 / 0 | 0.50 |

关键解读：

- A1 已基本修复：主 call gate 不再 target top-k 排序，`uses_transductive_target_call_ranking=false`；target stream 可以逐样本决定是否调用 LLM。
- A2 的单点风险也降低：source-threshold curve 中 `0.20-0.65` 的 unweighted F1 均超过 best-single 均值，最强点是名义 `0.25`，但报告时不应强调单点最优，而应强调低/中预算平台。
- A3 已修复：主阈值改为 `0.50:0.55`；`0.45` 只留 robustness。
- B1 已修复：runner、samples.csv 和 bootstrap 都补齐了 `accuracy` / `AUROC`，并写出 sample-level bootstrap CI。
- B2 已修复：`called conflict adopt` 和 `uncertainty-only adoption` 两个 ablation 都已补齐，50% 和 100% 都明显低于 gated TTCA，说明 adoption gate 和 source calibration 都不是装饰。
- `healthcare_mortality` 仍显示 budget 敏感性：streaming 30%/50%/100% 都达到 `0.9467`，但 realized call rate 分别为 `0.6667/0.8933/1.0000`，说明 source-threshold 在这个 target 上调用率偏高，不能写成低预算普适胜利。
- `weather_sf` 是 streaming 版主要负例：30% source-threshold 达到 `0.6590`，但 50%/100% 分别降到 `0.6099/0.5779`。这说明下一步 shared memory / distribution guard 应优先针对 label-collapse 或过量调用。

### `weather_sf` full-batch no-regression diagnostic：triggered JS cap

为避免只修 `weather_sf` 却伤到别的数据集，我补了一个触发式 JS cap diagnostic：只有当 uncapped selected prediction drift 已经高到阈值时，才应用 `js_drift_cap`。但当前实现的 drift/截断都基于完整 target test split 的预测分布，因此它仍是 batch replay diagnostic，不符合 no-peeking streaming 主协议。当前离线诊断点是 `cap=0.03, trigger=0.034`，用同一条 7 数据集曲线复核后：

- 其它 6 个数据集在所有预算点都保持不变。
- `weather_sf` 在 30% 和 40% 预算点也保持不变。
- `weather_sf` 从 45% 开始被温和截断，50%/100% 的 F1 分别从 `0.6099/0.5779` 提升到 `0.6210/0.6277`。
- 轻量 bootstrap（1k draws）显示 30%/40% 不变，50% 和 100% 的 F1、Acc 都稳定提升。

这条线只能证明 `weather_sf` 高预算退化主要来自可被分布约束抑制的 label-collapse。它不能作为 no-regression guard 主方案；后续如果要用，必须改写成 causal online guard，并在不看 target test 全量分布和 F1 的前提下预先锁定 `cap/trigger`。

### TTCA 提升空间评估（2026-06-16）

结论：TTCA 方向仍有做下去的空间，但当前 streaming source-threshold policy 只吃到了 oracle collaboration 上界的一小部分。接下来的增益不应继续来自 prompt/API，而应来自更好的在线 call gate、adoption gate、distribution guard 和 shared memory。

整体空间：

| metric | best single | oracle router | oracle gap | current best streaming TTCA | captured gap | remaining gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unweighted macro-F1 | 0.6581 | 0.7867 | +0.1286 | 0.6734 | 11.9% | +0.1133 |
| weighted macro-F1 | 0.5996 | 0.7581 | +0.1585 | 0.6165 | 10.7% | +0.1416 |

其中 current best streaming TTCA 是 source-threshold curve 的 nominal `0.25` 点，realized call rate `0.2808`。主协议点 nominal `0.30` 为 `0.6728`，捕获约 `11.4%` oracle gap；nominal `0.50` 为 `0.6655`，捕获约 `5.8%`；always-call 反而低于 best single。这说明“稀疏调用 + 保守采纳”是对的，但当前 reliability field 还远没有学会 oracle router。

逐数据集空间：

| dataset | oracle gap | best observed TTCA delta | 当前判断 |
| --- | ---: | ---: | --- |
| finance_sp500 | +0.1326 | +0.0023 | 空间大但当前几乎没吃到；LLM 单独弱于 encoder，多分类 adoption 需要更细状态。 |
| finance_nikkei | +0.1635 | +0.0061 | 空间大但 capture 低；需要 source-only learned router，而不是只靠 uncertainty。 |
| weather_ny | +0.1397 | +0.0303 | 已有稳定正信号，是 TTCA 最像样的 weather 正例。 |
| weather_sf | +0.2158 | +0.0334 / -0.0157 | 上界最大，但 50%/100% 过调用会塌缩；下一步最值得用 distribution guard 修。 |
| weather_hs | +0.1873 | +0.0145 | 有正信号但 capture 低；call gate 漏掉大量 conflict。 |
| healthcare_positive | +0.0614 | +0.0357 | 当前 capture 最好，说明 task-type threshold 在部分二分类任务上有效。 |
| healthcare_mortality | +0.0000 | +0.0000 | 没有 collaboration oracle gap；目标不是提升 F1，而是用更少调用逼近 always-LLM。 |

主要瓶颈：

- **Call gate 召回不足**：nominal `0.25/0.30` 只调用了约 `45.2%/49.4%` 的 conflict 样本，所以最多只能吃到一半左右的可救机会；但继续提高 budget 又会带来 harmful switch。
- **Adoption gate 有价值但还粗糙**：called-conflict ablation 在 `0.50/1.00` 明显低于 gated TTCA，说明 source precision gate 不是装饰；但 current gate 在高 budget 下仍产生 `7.86/13.43` 个 harmful switches，边际调用质量下降。
- **source threshold 存在跨 target 尺度漂移**：`weather_sf` nominal `0.50` realized call rate 达 `0.8963`，`healthcare_mortality` 达 `0.8933`，说明 source uncertainty threshold 不能单独控制 target 调用率。
- **finance 多分类还没有被解决**：两个 finance 数据集 oracle gap 大，但当前 TTCA 几乎没有 capture，说明二分类式 conflict precision threshold 不足以处理 `decrease/neutral/increase` 的细粒度转换。

现实目标：

- 短期合理目标不是接近 oracle，而是把 unweighted capture 从当前 `~12%` 提到 `20-30%`，对应 macro-F1 大约到 `0.684-0.697`。
- 中期如果 causal streaming memory/guard 能稳定修复 `weather_sf`，并让 finance 吃到少量 gap，`0.69+` 会比较有说服力。
- `0.70+` 需要真正 learned reliability router 或 shared memory，而不是继续调固定阈值。

下一步优先级：

1. **Causal streaming distribution guard**：在线维护历史前缀的 selected label distribution / JS drift / target uncertainty summary，先防止 `weather_sf` 过量调用和单向 label collapse；不能使用完整 target test split 的预测分布或未来样本分位数。
2. **Source-only reliability router**：用 LODO source calibration 训练 logistic regression / bucket table，特征包含 encoder entropy、margin、LLM agreement、retrieval purity、source precision bucket、task type。
3. **Default expert policy**：对 `healthcare_mortality` 这类 LLM source-dominant 任务，测试 source-calibrated LLM-default 或 cheaper early-exit，目标是降调用成本而不是追求 F1 增益。
4. **补统计稳健性**：bootstrap CI、paired test、纯 uncertainty adoption ablation，确认 `+0.015` 不是小样本偶然。
5. **weather_sf guard 收敛**：停止把 full-batch `triggered JS cap` 当候选主线；先实现 causal online 版本，再用 source/val 或预注册规则锁定 `cap/trigger`，目标是保住其它数据集不动，只修 `weather_sf` 的高预算退化。

### Expert Selection Suite：相关文献启发实验

2026-06-16 已新增零新 API 的 suite 脚本：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_ttca_expert_selection_suite.py
```

它把相关工作里最容易迁移到 TTCA 的几种路由/deferral 方法放到同一套结果里：

- `risk_coverage_source_threshold`：selective prediction 风格的 source-calibrated call gate。
- `encoder_only_logreg_call_gate`：真正的 encoder-side learned call gate，属于最接近“可部署 deferral router”的实验。
- `postcall_logreg_defer` / `postcall_correctness_calibration_margin`：post-call adoption router，主要测“谁更可能对”。
- `budgeted_cascade_uncertainty`：dynamic cascade / early-exit 风格。
- `online_weighted_majority` / `online_conflict_precision`：online expert advice 的诊断版。
- `oracle_router`：上界诊断。

全量 7 数据集结果已写入：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_expert_selection_suite/ttca_expert_selection_suite_7ds_static_base_released_incontext/
```

主结论：

- **最好可部署点仍然是 selective-prediction 风格的 source-calibrated risk-coverage gate。**
  - 七数据集平均最强点是 `risk_coverage_source_threshold`，nominal `0.25`，平均 `F1 = 0.6734`，`+0.0153` 超过 best single。
  - 这和当前主 TTCA 结果一致，说明“稀疏调用 + 保守采纳”是正确方向。
- **真正的 learned encoder-side call gate 有一点点帮助，但不如简单阈值。**
  - `encoder_only_logreg_call_gate` 平均 `F1 = 0.6575`，只比 best single 高 `+0.0241` 的个别 target 还不错，但总体不如 source-threshold curve 的最强点。
  - 说明现在主要瓶颈不是分类器形式，而是 feature 还不够强。
- **post-call adoption router 在高 LLM coverage 下能正向工作，但不是省调用方案。**
  - `postcall_logreg_defer` 和 `postcall_correctness_calibration_margin` 都能做到小幅正增益。
  - 它们更像“采纳谁”的问题，不是“要不要 call”的问题。
- **online expert advice 诊断版当前不稳定。**
  - `online_weighted_majority` 比 `online_conflict_precision` 稍好，但都没超过 source-threshold 主线。
  - 对 `finance_sp500` / `finance_nikkei` 这类数据反而伤得更明显，说明单纯在线加权还不够。
- **oracle 空间依然很大。**
  - `oracle_router` 平均 `F1 = 0.7867`，oracle gap 仍是 `+0.1286`。
  - 这再次说明未来主攻点应是 distribution guard + shared memory + 更好的 source-only router。

对 7 个 target 的直观判断：

- `weather_ny` / `weather_sf` 是最值得继续做 router 的地方，尤其 `weather_sf`。
- `healthcare_positive` 已经很接近收敛。
- `healthcare_mortality` 更像“学会不动”的任务。
- `finance_*` 仍是当前 TTCA 的薄弱环节，提示需要更细的多分类 adoption feature，而不是只靠二分类式 precision threshold。

### 薄弱点诊断

`weather_sf` 和 `finance_*` 之所以弱，和 `weather_ny / weather_hs / healthcare_*` 的差别比较明确：

- `weather_sf` 的 **oracle gap 最大**，而且 `encoder` / `LLM` 在 conflict 上的优势不稳定，helpful 与 harmful conflict 的 uncertainty 很接近，单靠 encoder uncertainty 很难分开。
- `weather_sf` 还表现出明显的 **call-rate 漂移**：source-calibrated 阈值在 target 上容易过调用，说明它更像分布尺度失配，不只是分类器本身的问题。
- `finance_sp500` / `finance_nikkei` 是 **三分类 + 强类别不平衡**，大头都是 `neutral`，而两位专家都偏向 `neutral`，conflict 主要发生在 `neutral` 和 `decrease/increase` 之间，路由规则需要更细粒度的 class-aware 状态。
- `finance_*` 的 conflict 里 helpful 和 harmful 都不少，但没有明显“简单 confidence 就能分开”的结构，所以 encoder-side learned gate 只带来很小增益。
- 相比之下，`weather_ny` 的 conflict 更稳定，`healthcare_positive` gap 小，`healthcare_mortality` 则是 LLM 明显支配 encoder，属于“学会不动”更重要。

一个简化判断是：

- `weather_sf` 更像 **uncertainty scale drift / label-collapse 风险**。
- `finance_*` 更像 **multi-class routing 细粒度不足**。

### Batch Top-K Replay Diagnostic：旧 locked-main table

下面保留旧 locked-main 结果，定位改为 batch top-k replay diagnostic。它对完整 target split 的 uncertainty 排序取 top-k，因此不能作为可部署 streaming TTCA 主结果，只能证明 sparse collaboration 有空间。

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py --device auto --source_group_mode domain --call_scorers uncertainty --call_budgets 0.30,0.50,1.00 --precision_thresholds '' --task_type_thresholds 0.45:0.55,0.50:0.55 --run_name ttca_sparse_call_gate_7ds_locked_main_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_locked_main_static_base_released_incontext/
```

整理后的旧 replay artifacts：

```text
experiments/time_series_multimodal_tta/artifacts/ttca_locked_main/
```

旧 replay protocol：

```text
call gate = encoder uncertainty
call budgets = 30% / 50%
adoption gate = task-type source precision threshold
binary threshold = 0.45 or 0.50
multi-class threshold = 0.55
always-call ablation = 100% call with the same adoption gate
```

旧 run 中 `0.45:0.55` 与 `0.50:0.55` 在当前七数据集上完全打平；按 A3 修复，写作时应默认引用更自洽的 `0.50:0.55`，`0.45:0.55` 只作为 robustness point。

七数据集 unweighted replay 表：

| method | call_rate | switch_rate | F1 | delta vs best single | correct / harmful |
|---|---:|---:|---:|---:|---:|
| Encoder only | 0.0000 | 0.0000 | 0.6217 | -0.0364 |  |
| LLM only | 1.0000 |  | 0.6345 | -0.0236 |  |
| Best single (oracle-selected expert) |  |  | 0.6581 | 0.0000 |  |
| Oracle router upper bound |  |  | 0.7867 | +0.1286 |  |
| TTCA locked 30% call | 0.3031 | 0.0758 | 0.6594 | +0.0013 | 12.71 / 3.71 |
| TTCA locked 50% call | 0.5024 | 0.1078 | 0.6738 | +0.0157 | 20.14 / 5.86 |
| TTCA always-call ablation | 1.0000 | 0.1553 | 0.6533 | -0.0048 | 28.71 / 13.57 |

七数据集 weighted-by-samples replay 表：

| method | call_rate | switch_rate | F1 | delta vs best single | correct / harmful |
|---|---:|---:|---:|---:|---:|
| Encoder only | 0.0000 | 0.0000 | 0.5838 | -0.0158 |  |
| LLM only | 1.0000 |  | 0.5753 | -0.0243 |  |
| Best single (oracle-selected expert) |  |  | 0.5996 | 0.0000 |  |
| Oracle router upper bound |  |  | 0.7581 | +0.1585 |  |
| TTCA locked 30% call | 0.3019 | 0.0690 | 0.6080 | +0.0085 | 15.71 / 4.56 |
| TTCA locked 50% call | 0.5011 | 0.1066 | 0.6184 | +0.0188 | 25.46 / 7.65 |
| TTCA always-call ablation | 1.0000 | 0.1712 | 0.5940 | -0.0056 | 37.97 / 18.50 |

逐数据集 top-k replay 结果：

| dataset | encoder F1 | LLM F1 | best single | oracle | TTCA 30% | TTCA 50% | always-call | TTCA 50% delta | threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| finance_sp500 | 0.3944 | 0.3410 | 0.3944 | 0.5270 | 0.3944 | 0.3967 | 0.3967 | +0.0023 | 0.55 |
| finance_nikkei | 0.4820 | 0.4014 | 0.4820 | 0.6455 | 0.4764 | 0.4896 | 0.4715 | +0.0077 | 0.55 |
| weather_ny | 0.6387 | 0.6412 | 0.6412 | 0.7809 | 0.6738 | 0.6756 | 0.6715 | +0.0344 | 0.45 |
| weather_sf | 0.5982 | 0.6256 | 0.6256 | 0.8414 | 0.6355 | 0.6473 | 0.5779 | +0.0217 | 0.45 |
| weather_hs | 0.6039 | 0.5779 | 0.6039 | 0.7912 | 0.6121 | 0.6255 | 0.6013 | +0.0216 | 0.45 |
| healthcare_positive | 0.9128 | 0.9076 | 0.9128 | 0.9742 | 0.9227 | 0.9351 | 0.9076 | +0.0223 | 0.45 |
| healthcare_mortality | 0.7219 | 0.9467 | 0.9467 | 0.9467 | 0.9008 | 0.9467 | 0.9467 | +0.0000 | 0.45 |

结论：

- 旧 top-k 30% 和 50% 都超过不可部署 best-single 均值，说明协作策略有学习空间。
- 旧 top-k 50% 在七个数据集上逐项不低于各自 best single；这是有用的 motivation，但依赖 target split 排序。
- always-call ablation 低于 best-single 均值，仍支持 “LLM is an on-demand consultant, not an always-on predictor”。
- 这张表不能再作为主 TTCA 结果；主表应使用上面的 source-threshold streaming 版本。

旧 top-k task-type sweep：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_sparse_call_gate.py --device auto --source_group_mode domain --call_scorers uncertainty,coarse_gain_x_uncertainty,coarse_precision_x_uncertainty --call_budgets 0.30,0.50,1.00 --precision_thresholds 0.55,0.60 --task_type_thresholds 0.45:0.55,0.50:0.55,0.45:0.60,0.50:0.60 --js_drift_caps 0.02,0.0225 --run_name ttca_sparse_call_gate_7ds_tasktype_threshold_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_tasktype_threshold_static_base_released_incontext/
```

旧 replay task-type reliability field：

```text
binary datasets: source_precision >= 0.45 or 0.50
multi-class finance: source_precision >= 0.55
```

旧 top-k replay 中 `0.45:0.55` 与 `0.50:0.55` 在当前七数据集上打平；按当前主协议，写作应优先引用更自洽的 `0.50:0.55`，并把 `0.45:0.55` 放到 robustness。JS cap `0.0200/0.0225` 在旧 50% top-k setting 下不改变结果，说明 replay call gate 已经基本抑制了 weather_sf 的大规模 label collapse。

call budget curve（`uncertainty + task_type_precision_threshold 0.45:0.55`）：

| call budget | actual call rate | switch rate | unweighted F1 | weighted F1 | vs best single | correct / harmful |
|---:|---:|---:|---:|---:|---:|---:|
| 30% | 0.303 | 0.076 | 0.6594 | 0.6080 | +0.0013 | 12.71 / 3.71 |
| 50% | 0.502 | 0.108 | 0.6738 | 0.6184 | +0.0157 | 20.14 / 5.86 |
| 100% | 1.000 | 0.155 | 0.6533 | 0.5940 | -0.0048 | 28.71 / 13.57 |

细 budget sweep（`0.25-0.75`）输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_fine_budget_tasktype_static_base_released_incontext/
```

结果显示 `50%` call 是当前峰值，但不是孤立单点：`45%-75%` call 全部超过 best-single 均值。主要曲线：

| call budget | unweighted F1 | weighted F1 | vs best single | correct / harmful |
|---:|---:|---:|---:|---:|
| 25% | 0.6589 | 0.6088 | +0.0008 | 11.86 / 3.00 |
| 30% | 0.6594 | 0.6080 | +0.0013 | 12.71 / 3.71 |
| 35% | 0.6621 | 0.6079 | +0.0040 | 14.29 / 4.57 |
| 40% | 0.6648 | 0.6083 | +0.0067 | 16.00 / 5.43 |
| 45% | 0.6715 | 0.6155 | +0.0134 | 18.57 / 5.57 |
| 50% | 0.6738 | 0.6184 | +0.0157 | 20.14 / 5.86 |
| 55% | 0.6705 | 0.6140 | +0.0124 | 20.86 / 6.86 |
| 60% | 0.6704 | 0.6135 | +0.0123 | 22.14 / 7.57 |
| 65% | 0.6721 | 0.6160 | +0.0140 | 23.43 / 7.86 |
| 70% | 0.6705 | 0.6137 | +0.0124 | 24.14 / 8.57 |
| 75% | 0.6701 | 0.6130 | +0.0120 | 24.71 / 9.00 |

逐数据集（50% call, task-type threshold `0.45:0.55`）：

| dataset | threshold | selected F1 | vs best single | vs encoder | called | switches | correct / harmful |
|---|---:|---:|---:|---:|---:|---:|---:|
| finance_sp500 | 0.55 | 0.3967 | +0.0023 | +0.0023 | 124/247 | 6 | 5 / 1 |
| finance_nikkei | 0.55 | 0.4896 | +0.0077 | +0.0077 | 124/247 | 29 | 15 / 6 |
| weather_ny | 0.45 | 0.6756 | +0.0344 | +0.0369 | 188/376 | 43 | 34 / 9 |
| weather_sf | 0.45 | 0.6473 | +0.0217 | +0.0491 | 188/376 | 42 | 34 / 8 |
| weather_hs | 0.45 | 0.6255 | +0.0216 | +0.0216 | 188/376 | 50 | 36 / 14 |
| healthcare_positive | 0.45 | 0.9351 | +0.0223 | +0.0223 | 43/85 | 8 | 5 / 3 |
| healthcare_mortality | 0.45 | 0.9467 | +0.0000 | +0.2248 | 38/75 | 12 | 12 / 0 |

关键解读：

- task-type threshold 把 `healthcare_mortality` 从 global threshold 的 `0.9169` 修到 `0.9467`，等于 always-LLM/best/oracle，同时没有破坏 finance。
- 旧 top-k replay 中七个数据集在 50% call 下全部不低于各自 best single；unweighted `0.6738`、weighted `0.6184` 是有用的 batch diagnostic，但不是当前可部署主结果。
- 30% call 已经略超 best single 均值，适合作为低预算主表点；50% call 是性能主表点；100% call 反而退化，继续支持 “LLM is an on-demand consultant, not an always-on predictor”。
- 这个结果把 reliability field 的第一版具体化为 `task type + source precision + encoder uncertainty`，比单纯讲 threshold 或 prompt 更像独立 TTCA 方法。

### 进一步探索：call scorer 与 threshold robustness

coarse call-scorer 细 sweep 输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_fine_budget_callscorers_static_base_released_incontext/
```

`coarse_gain_x_uncertainty` 和 `coarse_precision_x_uncertainty` 都接近 pure uncertainty，但没有实质超过当前主点：

| call scorer | requested budget | actual call rate | unweighted F1 | weighted F1 | vs best single | correct / harmful |
|---|---:|---:|---:|---:|---:|---:|
| uncertainty | 50% | 0.502 | 0.6738 | 0.6184 | +0.0157 | 20.14 / 5.86 |
| coarse_gain_x_uncertainty | 65% | 0.570 | 0.6736 | 0.6186 | +0.0155 | 21.14 / 6.43 |
| coarse_precision_x_uncertainty | 65% | 0.570 | 0.6736 | 0.6186 | +0.0155 | 21.14 / 6.43 |

解读：call 阶段可以保持简单，用 encoder uncertainty 做默认；source reliability 主要放在 adoption 阶段。coarse scorer 可以作为 robustness ablation，不必变成主方法复杂度。

task-type threshold grid 输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_sparse_call_gate/ttca_sparse_call_gate_7ds_tasktype_threshold_grid_static_base_released_incontext/
```

探索网格显示更严格的 finance/multi-class threshold `0.65` 在 replay 上略高：

| threshold pair | call budget | unweighted F1 | weighted F1 | vs best single | correct / harmful |
|---|---:|---:|---:|---:|---:|
| binary 0.45 / multi 0.55 | 50% | 0.6738 | 0.6184 | +0.0157 | 20.14 / 5.86 |
| binary 0.45 / multi 0.65 | 50% | 0.6754 | 0.6200 | +0.0173 | 19.57 / 5.29 |
| binary 0.50 / multi 0.65 | 50% | 0.6754 | 0.6200 | +0.0173 | 19.57 / 5.29 |
| binary 0.45 / multi 0.65 | 65% | 0.6738 | 0.6177 | +0.0157 | 22.86 / 7.29 |

这个 grid 只能作为下一轮候选，不能回头替换主协议：`multi=0.65` 是看过 target evaluation 后发现的更优探索点。写作时应把 `0.50:0.55` 作为当前主协议，把 `0.45:0.55` 和 `multi=0.65` 放到 appendix 的 threshold robustness / future candidate。

## 6. Reliability-Formula Diagnostic

为了回答“这些概率最后能不能归结到少数数值上”，新增一个零新 API 诊断脚本：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_ttca_reliability_formula_diagnostic.py
```

运行命令：

```text
CUDA_VISIBLE_DEVICES=0 /disk/dengjiehui/conda/envs/TimeCAP38/bin/python experiments/time_series_multimodal_tta/src/fnspid/run_ttca_reliability_formula_diagnostic.py --device auto --run_name ttca_reliability_formula_7ds_static_base_released_incontext
```

输出目录：

```text
experiments/time_series_multimodal_tta/runs_fnspid_structured/ttca_reliability_formula/ttca_reliability_formula_7ds_static_base_released_incontext/
```

### 数学归约

如果默认专家是 encoder，另一个专家是 LLM，那么每个 conflict sample 的真实切换收益可以写成：

```text
g_i = 1[LLM_i correct] - 1[encoder_i correct]
```

因此所有 routing / reliability / adoption 概率最终都应服务于一个标量：

```text
U_i = E[g_i | x_i]
```

决策规则很简单：

```text
switch to LLM iff U_i > cost_i
```

其中 `cost_i` 可以表示 LLM 调用成本、分布漂移惩罚、预算约束或 shared-memory guard。若先不考虑额外成本，阈值就是 `0`。

二分类 conflict 里两个专家冲突时必有一方正确，因此：

```text
g_i in {-1, +1}
p_i = P(LLM correct | x_i)
U_i = p_i - (1 - p_i) = 2p_i - 1
```

所以二分类采纳边界是 `p_i > 0.5`。这也解释了为什么主协议应使用 `binary threshold = 0.50`，而不是 `0.45`。

多分类里两个专家可能都错，所以不能只看 `P(LLM correct)`：

```text
U_i = P(helpful | x_i) - P(harmful | x_i)
```

这里：

```text
helpful = LLM correct, encoder wrong
harmful = LLM wrong, encoder correct
neutral = both correct or both wrong
```

这就是 finance 三分类必须比 weather/healthcare 二分类更保守的原因。

### 诊断结果

7 数据集 pooled conflict set：`597` 个 conflict，其中 `307` helpful、`263` harmful、`27` neutral。

每个数据集的 realized switch gain：

| dataset | conflict | helpful | harmful | neutral | mean gain | LLM conflict acc | encoder conflict acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| finance_sp500 | 77 | 38 | 26 | 13 | +0.1558 | 0.4935 | 0.3377 |
| finance_nikkei | 106 | 43 | 49 | 14 | -0.0566 | 0.4057 | 0.4623 |
| weather_ny | 95 | 50 | 45 | 0 | +0.0526 | 0.5263 | 0.4737 |
| weather_sf | 154 | 92 | 62 | 0 | +0.1948 | 0.5974 | 0.4026 |
| weather_hs | 143 | 67 | 76 | 0 | -0.0629 | 0.4685 | 0.5315 |
| healthcare_positive | 10 | 5 | 5 | 0 | 0.0000 | 0.5000 | 0.5000 |
| healthcare_mortality | 12 | 12 | 0 | 0 | +1.0000 | 1.0000 | 0.0000 |

候选少数标量包括：

- `source_expected_gain`
- `source_precision_as_binary_gain = 2p - 1`
- `encoder_uncertainty`
- `source_gain_x_uncertainty`
- `coarse_gain_x_uncertainty`
- post-call 的 `llm_minus_encoder_confidence / margin / entropy`

最佳 pooled scalar：

| scope | best scalar | AUC helpful-vs-harmful | Pearson(g) | Spearman(g) | top25 helpful | top25 harmful |
|---|---|---:|---:|---:|---:|---:|
| all datasets | source_gain_x_uncertainty | 0.6830 | 0.2777 | 0.3171 | 0.6933 | 0.2533 |
| weather | source_gain_x_uncertainty | 0.7044 | 0.3299 | 0.3635 | 0.7959 | 0.2041 |
| finance | encoder_uncertainty | 0.6938 | 0.2596 | 0.3116 | 0.6087 | 0.2609 |
| healthcare | encoder_minus_llm_entropy | 0.8706 | 0.6244 | 0.5385 | 1.0000 | 0.0000 |

### 结论

- 概念上可以归结到一个因变量：`U_i = E[g_i | x_i]`，也就是“切换的期望净收益”。
- 实验上不能只靠一个全局自变量。`source_gain_x_uncertainty` 是当前最好的通用近似，但 AUC 只有 `0.683`，说明它只能当第一版 reliability field。
- 更合理的结构是少数因变量 + 多数自变量：`call utility`、`adoption utility`、`distribution/memory penalty` 三个核心数值，分别由 entropy、source calibration、expert agreement、label-pair、LLM confidence、stream memory 等自变量估计。
- 这支持 TTCA 的叙事：我们不是要“改专家本身”，而是学习 frozen experts 之间的测试时协作效用函数。

## 当前协议的已知缺陷与修复状态

记录日期：2026-06-12。以下问题按写论文前的风险排序；已修项仍需在论文里保留审计说明。

### A1. call gate transductive 问题：已修主协议，旧结果降级

旧 `topk`/`select_top_k` 对整个 target split 的 uncertainty 排序取 top-k%，因此决定第一个样本是否调用 LLM 时已经用了未来 target 样本。该结果现在只保留为 batch replay diagnostic。

当前主协议已改为 `source_threshold`：用 source domains 的 uncertainty 分布校准固定阈值，target 流逐样本比较，并报告 realized call rate。runner summary 已写入：

```text
uses_transductive_target_call_ranking = false
supports_streaming_target_call_decisions = true
```

尚未完成的是 causal streaming JS/distribution guard；当前 JS cap 仍应只当 full-batch replay diagnostic，不能作为 future shared-memory ablation 的默认实现。后续 shared-memory 版本必须只读当前样本之前的 target 前缀。

### A2. "Locked" 单点事后注册风险：已缓解，不能主张单点最优

旧时间线确实是 threshold sweep -> fine budget sweep -> task-type threshold -> lock，因此 50% top-k 与 `0.45:0.55` 不能写成严格预注册主协议。

当前写法改为诚实路线：主证据使用 source-threshold risk/call-coverage curve。streaming curve 中 `0.20-0.65` nominal budget 的 unweighted F1 均超过 best-single 均值；最强点是 nominal `0.25`，但写作不主张单点最优，只主张低/中预算平台与 always-call 退化。

严格路线仍可作为后续：budget 与阈值通过 source-domain LODO 选定，target 上只评估一次。

### A3. binary threshold 0.45 决策论问题：已修

二分类 conflict 中采纳 LLM 的期望收益是 `p - (1 - p)`，盈亏平衡点是 `0.50`。主协议已改为 `0.50:0.55`；`0.45` 降级为 smoothing/robustness point。

### A4. source calibration 读 source datasets test labels：严格主协议 blocked

被 LLM coverage 限制所迫（released predictions 只覆盖 test split），source calibration 仍使用 source datasets 的 test labels。runner 输出 JSON 已增加：

```text
uses_source_test_labels_for_calibration = true
```

文档与论文中必须写明这是 coverage 限制下的 diagnostic 妥协。最终协议要么换 self-generated tune predictions（连带第 2 节的分布差异 ablation），要么保持此声明。

2026-06-18 已新增严格 dev-only 调参入口：

```text
experiments/time_series_multimodal_tta/src/fnspid/run_ttca_strict_dev_tune.py
```

该脚本只允许 `train/val` 侧信息参与超参数选择，拒绝 target/source test labels、target-wide top-k、full-batch JS cap，并要求显式传入 dev-only LLM predictions。对现有 `offline_llm_incontext_val.jsonl` 做 preflight 后，dev LLM coverage 几乎为 0：

| dataset | val n | dev LLM covered |
| --- | ---: | ---: |
| finance_sp500 | 249 | 1 |
| finance_nikkei | 249 | 1 |
| weather_ny | 378 | 0 |
| weather_sf | 378 | 0 |
| weather_hs | 378 | 0 |
| healthcare_positive | 86 | 0 |
| healthcare_mortality | 75 | 0 |

因此严格论文主协议当前不能继续调 TTCA 超参数；必须先为 dev split 生成同等 LLM predictions，再用 strict dev-only tuner 锁定 `call_scorer`、`call_budget`、task-type thresholds 等超参数，最后 target test 只评估一次。

### B1. 缺统计稳健性：已修

现在已补 sample-level bootstrap CI，主表可以直接写成 `estimate [low, high]` 形式。专家冻结没有 seed 方差，但仍建议保留 paired evidence：

- 30%/50% 主协议和 30%/50% `uncertainty-only adoption` 的 bootstrap CI 已写出。
- sign-test 以 streaming curve 计，当前 50% source-threshold 是 5 正 1 平 1 负，不再沿用旧 top-k 的 6 正 1 平 0 负结论。

### B2. adoption gate 的独立价值 ablation：已修

source-threshold 50% 下 gated TTCA unweighted `0.6655`，called-conflict ablation `0.6537`，`uncertainty-only adoption` `0.6421`；100% 下 gated `0.6537`，called-conflict `0.6352`，`uncertainty-only adoption` `0.6421`。这说明 source precision adoption gate 和 source-calibrated reliability field 都有独立价值。

### B3. healthcare_mortality 的 budget 敏感性：已记录，仍需小心写

旧 top-k 里 50% call 恰好捕到全部 12 个 conflict（12 correct / 0 harmful），30% call 掉到 `0.9008`。新 source-threshold streaming 里 30%/50%/100% 都达到 `0.9467`，但 realized call rate 分别为 `0.6667/0.8933/1.0000`，说明它不是低预算胜利，不能只写成 task-type threshold 的单独功劳。

### B4. 主表缺指标和缺与正式 TTA baseline 的对比：部分完成

- Phase 3 规定 macro-F1 / accuracy / AUROC 三指标；现在 TTCA runner、samples.csv 和 bootstrap CI 已补齐这三项。
- 论文最终还需要回答 "TTCA vs 已有 TTA baselines（TDA/DPE/LoRA-TTT/NTTA/TTRV，同一 BaseF1 口径）"，这张同口径合并表仍未整理。

### C. 文档结构（低优先级）：部分修

- "修订后的 TTCA 实验流程"（Phase 0-7）与第 4/5 节大量重复（命令、协议写了两遍），会失同步；Phase 部分应只留协议原则，run 命令与结果归第 4/5 节。
- 章节编号混乱：前半 `## 1/2/3 + Phase`，后半 `## 4/5`。
- 新 streaming artifacts 已给 oracle / best-single 行标注 `deployable=false`；旧 locked-main artifacts 仍是历史 replay 表。

### 修复顺序

1. A4：先生成 dev-only LLM predictions，运行 `run_ttca_strict_dev_tune.py` 锁定超参数；在这之前 TTCA 只能保留为 diagnostic。
2. A1/B3：在 strict hparams 锁定后，再实现 causal streaming distribution guard/shared memory，优先处理 `weather_sf` 高调用率退化。
3. B4：补正式 TTA baseline 同表。
4. C：最后清理章节结构，减少 Phase 与结果段重复。

## 论文写作注意

- oracle 数字只能作为 motivation 上界，必须标注 oracle 使用 test label、`deployable=false`。
- 不能用二分类 conflict oracle accuracy 论证互补性，用 encoder-only-correct / llm-only-correct 双侧非零论证。
- 报告 router 结果时必须同时给 always-encoder / always-LLM / best-single 三个基准，并说明 best single 不可部署。
- healthcare_mortality 永远作为 "学会不动" 的检验集报告，不能从主表剔除。
- 主 TTCA 结果使用 source-threshold streaming artifacts；旧 top-k sparse-call 只能作为 replay diagnostic。
- 单点 budget/threshold 的最优性主张受 A2 事后注册问题约束；优先主张 source-threshold curve 的低/中预算平台与 always-call 退化，而不是单个预算点。
