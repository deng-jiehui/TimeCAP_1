# TimeCAP Table 2 风格对比表

这份文档把表格排成接近论文 Table 2 的样式：

- 方法在行
- 主对照表按 `Weather / Finance / Healthcare (TP) / Healthcare (MT)` 排列
- `F1` 和 `AUC` 拆成相邻两列显示
- 7 个底层数据集的明细保留在后面

缩写说明：

- `NY`: weather_ny
- `SF`: weather_sf
- `HS`: weather_hs
- `SP`: finance_sp500
- `NK`: finance_nikkei
- `MT`: healthcare_mortality
- `TP`: healthcare_positive

重要说明：

- `LLMTime`、`PromptCast` 的本地运行结果只有离散标签，没有置信分数，所以本地 `AUC` 记为 `-`
- `TimeCAP (paper)` 的数值来自本地论文 PDF 的 Table 2 文字层提取
- 当前仓库公开的 `released in-context` 结果不等同于论文 Table 2 最终 `TimeCAP`，所以主对比里仍然使用论文值
- 主对照表里的 `Weather` 取 `NY / SF / HS` 的平均，`Finance` 取 `SP / NK` 的平均

## 1. 主对照表（包含 TimeXL）

这一张就是主表，直接按 `F1` 和 `AUC` 分列显示：

- `LLMTime`: `artifacts/baselines/prompt_glm47_serial/llmtime`
- `PromptCast`: `artifacts/baselines/prompt_glm47_serial/promptcast`
- `GPT4TS`: `artifacts/baselines/trainable/gpt4ts`
- `Time-LLM`: `artifacts/baselines/trainable/time-llm`
- `TimeXL`: `artifacts/baselines/trainable/timexl`
- `TimeCAP (paper)`: 论文 Table 2 原值

| Method | Weather F1 | Weather AUC | Finance F1 | Finance AUC | Healthcare (TP) F1 | Healthcare (TP) AUC | Healthcare (MT) F1 | Healthcare (MT) AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLMTime (local, glm-4.7) | 0.473 | - | 0.189 | - | 0.909 | - | 0.923 | - |
| PromptCast (local, glm-4.7) | 0.558 | - | 0.333 | - | **0.987** | - | **0.970** | - |
| GPT4TS (local) | 0.479 | 0.622 | 0.277 | 0.436 | 0.909 | 0.984 | 0.464 | 0.932 |
| Time-LLM (local) | 0.517 | 0.628 | 0.314 | 0.550 | 0.935 | 0.968 | 0.814 | 0.915 |
| **TimeXL (local)** | **0.525** | **0.580** | **0.298** | **0.587** | **0.623** | **0.690** | **0.561** | **0.940** |
| **TimeCAP (paper)** | **0.641** | **0.699** | **0.413** | **0.593** | 0.962 | **0.995** | 0.947 | **1.000** |

## 2. 底层数据集明细

下面这张表保留 7 个底层数据集的逐项结果，方便回看 `NY / SF / HS / SP / NK / MT / TP`：

| Method | NY | SF | HS | SP | NK | MT | TP | Avg. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLMTime (local, glm-4.7) | 0.522 / - | 0.412 / - | 0.484 / - | 0.172 / - | 0.206 / - | 0.923 / - | 0.909 / - | 0.518 / - |
| PromptCast (local, glm-4.7) | 0.607 / - | 0.503 / - | 0.564 / - | 0.302 / - | 0.364 / - | **0.970 / -** | **0.987 / -** | 0.614 / - |
| GPT4TS (local) | 0.448 / 0.583 | 0.413 / 0.604 | 0.575 / 0.679 | 0.285 / 0.329 | 0.269 / 0.544 | 0.464 / 0.932 | 0.909 / 0.984 | 0.480 / 0.665 |
| Time-LLM (local) | 0.566 / 0.689 | 0.413 / 0.571 | 0.571 / 0.625 | 0.304 / 0.552 | 0.324 / 0.547 | 0.814 / 0.915 | 0.935 / 0.968 | 0.561 / 0.696 |
| **TimeXL (local)** | **0.597 / 0.616** | **0.439 / 0.566** | **0.538 / 0.559** | **0.327 / 0.596** | **0.269 / 0.578** | **0.561 / 0.940** | **0.623 / 0.690** | **0.479 / 0.649** |
| **TimeCAP (paper)** | **0.676 / 0.745** | **0.632 / 0.676** | **0.614 / 0.675** | **0.398 / 0.546** | **0.428 / 0.640** | 0.947 / **1.000** | 0.962 / **0.995** | **0.665 / 0.754** |

## 3. 论文 Table 2 节选

下面这张表只保留论文里的 5 个方法，方便和上面的主表分开看：

- `LLMTime`
- `PromptCast`
- `GPT4TS`
- `Time-LLM`
- `TimeCAP`

| Method | Weather F1 | Weather AUC | Finance F1 | Finance AUC | Healthcare (TP) F1 | Healthcare (TP) AUC | Healthcare (MT) F1 | Healthcare (MT) AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLMTime (paper) | 0.572 | 0.615 | 0.236 | 0.501 | 0.802 | 0.817 | 0.769 | 0.804 |
| PromptCast (paper) | 0.474 | 0.387 | 0.304 | 0.502 | 0.727 | 0.768 | 0.695 | 0.869 |
| GPT4TS (paper) | 0.554 | 0.637 | 0.291 | 0.473 | 0.774 | 0.879 | 0.901 | 0.992 |
| Time-LLM (paper) | 0.594 | 0.639 | 0.326 | 0.539 | 0.671 | 0.864 | 0.659 | 0.926 |
| **TimeCAP (paper)** | **0.641** | **0.699** | **0.413** | **0.593** | **0.962** | **0.995** | **0.947** | **1.000** |

## 4. 直接结论

- 如果只看整体平均，当前仍然是 `TimeCAP (paper)` 最强，平均 `F1 / AUC = 0.665 / 0.754`
- 在当前本地复现实验里，`PromptCast + glm-4.7` 的 `F1` 明显强于其他 baseline，尤其在两个 healthcare 数据集上超过了论文里的 `TimeCAP`
- 在当前本地 trainable baseline 里，`Time-LLM` 仍然是平均表现最强的一条；`TimeXL` 的平均 `AUC = 0.649`，低于 `GPT4TS` 的 `0.665`，而平均 `F1 = 0.479` 仍略低于 `GPT4TS` 的 `0.480`

## 5. 为什么本地 Prompt 方法没有 AUROC

原因不是忘记算，而是当前实现没有概率输出：

- `LLMTime` / `PromptCast` 当前只保存了离散标签文本
- `parse_label_text` 会把文本直接映射成类别 id
- 没有连续置信分数时，AUROC 不可严格定义

所以这份表里：

- 论文 Table 2 节选保留了论文自己的 `AUC`
- 本地 prompt baseline 对照表把 `AUC` 标成 `-`

## 6. 相关文件

- 对比表文件本身：`/disk/dengjiehui/Projects/TimeCAP/docs/TIMECAP_TABLE2_COMPARISON.md`
- 本地 prompt baselines：`/disk/dengjiehui/Projects/TimeCAP/artifacts/baselines/prompt_glm47_serial`
- 本地 trainable baselines：`/disk/dengjiehui/Projects/TimeCAP/artifacts/baselines/trainable`
- 本地 TimeXL 结果：`/disk/dengjiehui/Projects/TimeCAP/artifacts/baselines/trainable/timexl`
- 论文差异说明：`/disk/dengjiehui/Projects/TimeCAP/artifacts/reproduction/REPORT.md`

## 7. TTCA / MyStructured 的合规 SOTA 路线

为了和论文 Table 2 比主结果，不能从已有 test-picked `offline_fixed_*` 结果里挑最好的一条直接宣称 SOTA。当前合规路线是：

- 只在 validation split 上生成 LLM in-context 预测。
- 用 `lock_timecap_table2_val_llm_fusion.py` 在 validation 上锁定一个全局 fusion candidate。
- 再用 `run_timecap_table2_locked_llm_fusion.py` 按锁定 manifest 上 test 做最终评测；final 命令行不接受阈值、fusion mode、grid 等调参参数。

当前新增脚本：

- `experiments/time_series_multimodal_tta/src/fnspid/run_timecap_val_llm_generation_all.py`
- `experiments/time_series_multimodal_tta/src/fnspid/lock_timecap_table2_val_llm_fusion.py`
- `experiments/time_series_multimodal_tta/src/fnspid/run_timecap_table2_locked_llm_fusion.py`

状态说明：验证集 LLM 预测需要先跑完并通过 coverage guard，之后才会产生 `locked_fusion_manifest.json`。在这之前，已有“超过 TimeCAP”的结果只能作为 diagnostic/headroom，不作为论文主表 claim。
