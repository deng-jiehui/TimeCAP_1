# Remaining TTA Paper Reproduction Plan

本文档记录三个尚未做成正式 TimeCAP-adapted baseline 的参考论文：BATCLIP、VQ-TTT 和 SDA。如果后续要补齐它们，按本文档拆实现、运行和审计步骤。

重要口径：

- 这三项都只能写成 `TimeCAP-adapted baseline`，不能写成原论文完全复现。
- 正式对比必须继续使用统一 `BaseF1 = MyStructuredModel + static evidence-context adapter`。
- adapter 只用 train labels 拟合，gate 只用 val/tune split 选择。
- TTA/TTT 更新、synthetic 生成、超参选择都不能读 test label。
- TTA 效果差也必须保留真实结果，不能 fallback 到 base。
- 不能把 TDA cache/logits/confidence、DPE prototype/logits、LoRA 权重或 in-context prediction 当作这些新 baseline 的内部组件。

## 参考资料

本地参考文件：

- `references/batclip_bimodal_online_tta_clip_iccv2025.pdf`
- `references/visual_quality_paradox_mllm_arxiv2506.15645.pdf`
- `references/everything_to_the_synthetic_sda_cvpr2025.pdf`
- `references/tta_vlm_paper_notes_no_tda.md`

公开页面：

- BATCLIP: https://openaccess.thecvf.com/content/ICCV2025/html/Maharana_BATCLIP_Bimodal_Online_Test-Time_Adaptation_for_CLIP_ICCV_2025_paper.html
- Visual Quality Paradox / VQ-TTT: https://arxiv.org/abs/2506.15645
- Everything to the Synthetic / SDA: https://arxiv.org/abs/2406.04295

## 共同前置步骤

1. 精读本地 PDF 和官方实现。
   - 抽取每篇论文的核心模块、loss、更新对象、在线/离线协议和超参。
   - 单独记录哪些机制可以映射到 TimeCAP，哪些机制因为缺少图像、CLIP prompt 或扩散图像模型而不能原样复现。
   - 更新 `references/tta_vlm_paper_notes_no_tda.md`，把三篇的 TimeCAP 映射写清楚。

2. 固定实验边界。
   - 数据集仍是七个 TimeCAP released 数据集。
   - base run 仍用 phase summary token-transformer 主 run。
   - 正式结果文件后缀使用 `*_static_evctx_base.json`。
   - 结果表仍以 `f1_macro` 为主，附带 accuracy 和 AUROC。

3. 复用现有评估基础设施。
   - 优先扩展 `src/fnspid/ttt_structured_only.py` 的 `--method`。
   - 同步扩展 `src/fnspid/run_static_evctx_tta_baselines.py` 的 baseline specs。
   - 同步扩展 `src/fnspid/summarize_static_evctx_tta_baselines.py` 的抽取和审计逻辑。
   - 如果某个方法需要额外训练阶段，新增单独 runner，不要把长训练逻辑硬塞进主 TTA evaluator。

4. 统一审计字段。
   每个结果 JSON 至少要包含：

   ```text
   method
   baseline_name
   static_base.enabled = true
   static_base.stage = evidence_context_adapter
   eval_base
   eval_best 或 test_metrics
   eval_delta 或 eval_delta_from_base
   selection_policy = true_tta_no_base_fallback
   selection_guard = selected_best_nonbase_true_tta
   ```

5. 统一失败保护。
   - 如果 tune 上所有 TTA 配置都比 base 差，仍选择 best non-base TTA 行。
   - `selection_min_delta` 只作为诊断字段。
   - summary 脚本必须统计 negative deltas preserved。

## 1. BATCLIP TimeCAP-adapted Baseline

### 论文机制

BATCLIP 是 CLIP 上的 bimodal online TTA。核心不是只调 image side，而是同时强化 image feature 与 text feature 的对齐：用 pseudo-label 得到 image class prototype，再增强它和对应 text feature 的关联。

### TimeCAP 映射

| BATCLIP 概念 | TimeCAP 映射 |
|---|---|
| image encoder | `price_encoder` / time-series encoder |
| image feature | `time_series` segment 或 fused embedding |
| text feature | `summary_text` segment，或 static evidence-context adapter 的 text-side feature |
| image class prototype | 测试流中按 pseudo-label 更新的 time-series class prototype |
| text class feature | train split 上按 label 聚合的 summary/evidence class prototype |
| bimodal alignment | time-series prototype 与 text prototype 的 cosine alignment |

### 实现步骤

1. 新增方法入口。
   - 在 `ttt_structured_only.py` 增加 `--method batclip`。
   - 增加参数：

     ```text
     batclip_adapter = linear / lora
     batclip_steps
     batclip_lr
     batclip_momentum
     batclip_confidence_threshold
     batclip_alignment_weight
     batclip_entropy_weight
     batclip_kl_weight
     batclip_queue_size
     batclip_text_source = summary_text / evidence_context
     ```

2. 构建 text-side class prototypes。
   - 只用 train split labels。
   - 对每类聚合 `summary_text` 或 evidence-context text-side feature。
   - 保存 class count、missing class、prototype norm 诊断。

3. 构建 online time-series prototypes。
   - 测试流逐样本处理。
   - pseudo-label 来自当前 base/static-base prediction。
   - 只有 confidence 达标的样本可更新 prototype。
   - prototype 更新用 EMA 或 bounded queue，不能用 test label。

4. 加入轻量可训练适配器。
   - 最小实现：在 time-series feature 后接 `Linear(dim, dim)` residual adapter，base model 全冻结。
   - 更贴近论文的实现：只给 `price_encoder` 后部 attention 加 LoRA，类似现有 LoRA-TTT，但 loss 换成 BATCLIP alignment。

5. 定义无标签 loss。
   - alignment loss：让当前 time-series feature 或 class prototype 靠近 pseudo-label 对应 text prototype。
   - entropy loss：降低当前预测熵。
   - KL loss：限制 adapted logits 不要远离 base logits，避免 collapse。
   - 总 loss 示例：

     ```text
     loss = alignment_weight * alignment_loss
          + entropy_weight * entropy_loss
          + kl_weight * KL(adapted_probs, base_probs)
     ```

6. tune 和 test。
   - val/tune split 上选择超参。
   - test split 固定 best tune config。
   - 输出 `batclip_bimodal_online_tta_static_evctx_base.json`。

7. 审计。
   - 检查 update_count、prototype_update_count、alignment_loss、entropy_loss。
   - 检查没有 DPE/TDA 内部字段。
   - 检查负 delta 不 fallback。

### 最小可交付版本

- `batclip_adapter=linear`
- text source 固定为 `summary_text`
- time prototype 用 EMA
- 每样本 1 step online update
- 七数据集跑通并进入统一 summary 表

### 主要风险

- 与 DPE-strict 看起来相似，需要在文档中明确区别：BATCLIP 的核心是 train text prototype 与 online time prototype 的 alignment loss；DPE-strict 是 prototype matching 和 residual prototype adaptation。
- 如果 pseudo-label 偏置严重，alignment 会把 time prototype 推向错误 text class，需要 confidence gate 和 KL regularization。

## 2. VQ-TTT TimeCAP-adapted Baseline

### 论文机制

VQ-TTT 针对 MLLM 的 visual-quality paradox，核心是测试时自适应输入质量：在冻结 vision encoder 前加入可学习低秩频率调制 kernel，并只用 LoRA 微调浅层 vision encoder。

### TimeCAP 映射

| VQ-TTT 概念 | TimeCAP 映射 |
|---|---|
| image visual quality | time-series quality / frequency profile / volatility profile |
| low-rank frequency kernel | time-series FFT band gate、低秩 temporal filter 或 phase-band gate |
| frozen vision encoder | `price_encoder` |
| shallow vision LoRA | `price_encoder` 前/浅层 attention LoRA |
| model preference alignment | entropy、augmentation consistency、masked reconstruction |

### 实现步骤

1. 新增方法入口。
   - 在 `ttt_structured_only.py` 增加 `--method vq_ttt`。
   - 增加参数：

     ```text
     vq_ttt_filter = fft_low_rank / conv_low_rank / phase_gate
     vq_ttt_rank
     vq_ttt_steps
     vq_ttt_lr
     vq_ttt_lora_rank
     vq_ttt_lora_alpha
     vq_ttt_lora_layers = shallow / last / none
     vq_ttt_entropy_weight
     vq_ttt_consistency_weight
     vq_ttt_reconstruction_weight
     vq_ttt_num_views
     ```

2. 实现 time-series quality modulator。
   - 输入是原始 time-series tensor。
   - 初始化为 identity，保证 step=0 时等于 base。
   - 版本 A：FFT low-rank band gate，对频率幅度做小幅可学习调制。
   - 版本 B：低秩 temporal convolution filter。
   - 版本 C：phase token gate，只在 phase tokenizer 下启用。

3. 接入浅层 LoRA。
   - 复用现有 LoRA-TTT 注入逻辑。
   - 默认只允许 `price_encoder` 浅层或后部少量 attention。
   - 不更新 summary/evidence/text branch，不更新 classification head。

4. 定义无标签目标。
   - entropy loss：降低 adapted logits entropy。
   - consistency loss：原始输入、轻微噪声输入、mask 输入的预测保持一致。
   - reconstruction loss：复用现有 masked time-series reconstruction 或 pooled representation reconstruction。
   - 可选 quality regularization：限制 frequency gate 偏离 identity 的幅度。

5. tune 和 test。
   - val/tune split 上选择 filter 类型、rank、steps、loss 权重。
   - test split 使用固定配置。
   - 输出 `vq_ttt_timecap_adapted_static_evctx_base.json`。

6. 审计。
   - 记录 frequency_gate_norm、mean_filter_delta、lora_abs_delta、selected_view_fraction。
   - 检查 `vq_ttt_steps > 0` 或 filter delta 非零，避免选中 base 行。
   - 负 delta 必须保留。

### 最小可交付版本

- `vq_ttt_filter=fft_low_rank`
- `vq_ttt_lora_layers=none` 或 shallow LoRA 二选一先跑 smoke
- 每样本 1 step，rank=4 或 rank=8
- 先跑七数据集小 grid，再决定是否加入 shallow LoRA

### 主要风险

- TimeCAP 的时间序列频率调制不等于图像视觉质量调制，必须写成 adapted baseline。
- FFT filter 容易放大噪声，必须加 identity regularization。
- 如果和 LoRA-TTT 结果完全一样，说明 modulator 没有实际生效，需要审计 filter delta。

## 3. SDA TimeCAP-adapted Baseline

### 论文机制

SDA 关注 diffusion-driven TTA 中 synthetic domain 与 source domain 对深度模型不对齐的问题。核心做法是构建 synthetic domain，并让 source model 通过 synthetic data fine-tuning 对齐到 synthetic domain；论文还使用 Mix of Diffusion 缓解 conditional 和 unconditional diffusion model 之间的 misalignment。

### TimeCAP 映射

| SDA 概念 | TimeCAP 映射 |
|---|---|
| source-domain model | `MyStructuredModel + static evidence-context adapter` 对应的固定训练结果 |
| conditional diffusion synthetic labeled samples | class-conditional synthetic time-series generator |
| unconditional diffusion noising/denoising | time-series denoise / perturb-recover transform |
| synthetic-domain alignment fine-tuning | 在 synthetic train set 上微调 model copy 或 lightweight adapter |
| target-to-synthetic input transform | test 输入经过同一个 perturb-recover 或 denoise transform |

### 实现步骤

1. 先做可行性调研。
   - 确认是否已有可用 time-series diffusion / TimeGAN / score model 代码。
   - 如果没有，先实现非扩散 proxy，不能直接声称 SDA 完整复现。
   - 记录每个数据集的 class balance、sequence length、feature dimension。

2. 设计 synthetic generator。
   - 版本 A：class-conditional bootstrap generator，按 train split 采样窗口、加噪声、时间 warping。
   - 版本 B：class-conditional time-series diffusion generator。
   - 版本 C：事件/summary 文本不合成，只复用 train text prototype，先做 time-series-only SDA。
   - 所有 synthetic labels 只能来自 train labels。

3. 设计 Mix-of-Diffusion proxy。
   - 如果有 diffusion：conditional generator 生成 labeled synthetic，再用 unconditional noising/denoising 统一 synthetic domain。
   - 如果没有 diffusion：用统一 perturb-recover pipeline 作为 proxy，例如 jitter、mask、smooth、denoise autoencoder。
   - proxy 结果必须标记为 `SDA-proxy TimeCAP-adapted baseline`。

4. 训练 synthetic-domain model。
   - 不在原 checkpoint 上原地训练，必须拷贝 model。
   - 选择两种安全范围之一：

     ```text
     option 1: train lightweight adapter only
     option 2: fine-tune classifier head + adapter
     ```

   - 不更新或污染正式 base checkpoint。
   - val split 只用于选择 synthetic ratio、lr、epoch、adapter scope。

5. 测试时 target-to-synthetic transform。
   - 对 test time-series 输入应用同一 denoise/perturb-recover transform。
   - summary/evidence branch 保持不变，除非后续有可信文本 synthetic pipeline。
   - 输出 transformed input 诊断：mean_delta、spectral_delta、missingness_delta。

6. 新增 runner。
   SDA 有额外训练阶段，建议新增：

   ```text
   src/fnspid/train_sda_synthetic_model.py
   src/fnspid/run_sda_static_evctx_baselines.py
   ```

   不建议只塞进 `ttt_structured_only.py`，否则主 evaluator 会变得过重。

7. 输出和审计。
   - 结果文件建议命名：

     ```text
     sda_timecap_adapted_static_evctx_base.json
     ```

   - 必须记录：

     ```text
     synthetic_generator
     synthetic_num_samples
     synthetic_class_counts
     synthetic_transform
     trainable_parameters
     selected_epoch
     uses_test_labels = false
     ```

   - 汇总脚本要把 SDA 单独列为 `offline synthetic-domain adaptation baseline`，不要和 online TTA 混为一类。

### 最小可交付版本

- 先做 `SDA-proxy`，不做完整 diffusion。
- synthetic generator 用 class-conditional bootstrap + noise/smoothing。
- 只训练 lightweight adapter 或 classifier head。
- 七数据集跑通后再评估是否值得上真正 diffusion generator。

### 主要风险

- 这是三篇里成本最高的一项，需要 synthetic data 质量控制和额外训练。
- 如果没有真正 diffusion/MoD，只能叫 proxy，不能叫 full SDA reproduction。
- 合成数据可能泄漏标签先验或 class balance，需要记录 synthetic class counts 和 sampling rule。
- 如果文本模态不合成，方法本质上是 time-series-side SDA，需要在表格里标注。

## 推荐实施顺序

1. BATCLIP。
   - 与现有 DPE-strict/NTTA 共享 prototype、pseudo-label、confidence gate 基础设施。
   - 最容易形成一个干净的 online TTA baseline。

2. VQ-TTT。
   - 可复用 LoRA-TTT 的注入、episodic update 和 reconstruction loss。
   - 主要新增 time-series frequency modulator。

3. SDA。
   - 需要 synthetic generator 和额外训练 runner。
   - 建议先做 proxy，再决定是否投入完整 diffusion 版本。

## 预期新增正式结果数量

如果三篇都覆盖七个主数据集：

```text
BATCLIP: 7 files
VQ-TTT: 7 files
SDA/SDA-proxy: 7 files
total: 21 files
```

加上当前 79 个正式 `*_static_evctx_base.json` 文件，完整扩展后预计为 100 个正式结果文件。若 SDA 先只做 finance 或只做 time-series-only smoke，则不要并入主表，只放诊断表。

## Definition of Done

每个新增 baseline 完成时必须满足：

1. 有独立 `--method` 或独立 runner。
2. 有 `*_static_evctx_base.json` 正式输出。
3. `py_compile` 通过。
4. 七数据集 runner 可重复执行，已存在文件会 skip。
5. strict summary 通过：

   ```text
   missing_files = 0
   bad_count = 0
   ```

6. summary 中 BaseF1 对每个数据集完全一致。
7. 负 delta 被保留。
8. `ARCHITECTURE_AND_TTA_BASELINES.md` 更新对应方法说明和正式结果表。
9. 文档明确写成 `TimeCAP-adapted baseline`，不写成 original paper reproduction。

## TTCA Direction Diagnostics

TTCA（Test-Time Collaboration Adaptation）方向的 oracle / tune-gate / LODO router 诊断，以及修订后的主实验流程已移至独立文档：

```text
experiments/time_series_multimodal_tta/TTCA_DIRECTION_DIAGNOSTICS.md
```

当前 TTCA 流程已经从 "训练 supervised router" 改为：

```text
oracle upper bound
  -> LODO/source-prior diagnostic
  -> target-side sparse adoption diagnostic
  -> target-side sparse LLM-call gate
  -> task-type reliability field
  -> risk/call-coverage curve
  -> shared-memory / distribution-guard ablation
```

当前 TTCA 已从旧的 target top-k replay protocol 改为 source-threshold streaming protocol：用 source-domain uncertainty 分布校准固定 call threshold，target 流逐样本决策，并报告 realized call rate。主阈值改为 `binary=0.50 / multi=0.55`。七数据集 streaming curve 显示 `0.20-0.65` 名义预算的 unweighted F1 均超过 best-single 均值；主点中 30% nominal / 34.69% realized call 达到 unweighted `0.6728`、weighted `0.6159`，50% nominal / 52.72% realized call 达到 unweighted `0.6655`、weighted `0.6065`。整理后的主表在：

```text
experiments/time_series_multimodal_tta/artifacts/ttca_streaming_source_threshold/
```

旧 `ttca_locked_main/` top-k 结果保留为 batch replay diagnostic，不再作为可部署 TTCA 主证据。

本文档只保留 BATCLIP / VQ-TTT / SDA baseline 复现计划；TTCA 后续实验按 `TTCA_DIRECTION_DIAGNOSTICS.md` 和 `EXPERIMENT_PLAN.md` 的新流程执行。
