# TimeCAP 四个 Baseline 流程图

这份文档对应当前仓库 `/disk/dengjiehui/Projects/TimeCAP` 下的 baseline 实现，而不是只画原论文里的概念图。

对应代码入口：

- `LLMTime` / `PromptCast`：[baselines/run_prompt_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_prompt_baseline.py)
- `GPT4TS`：[baselines/run_gpt4ts_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_gpt4ts_baseline.py)
- `Time-LLM`：[baselines/run_time_llm_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_time_llm_baseline.py)

补充说明：

- `LLMTime`、`PromptCast`、`Time-LLM` 在这个仓库里都已经适配成了 TimeCAP 的离散事件分类任务。
- `GPT4TS` 和 `Time-LLM` 是可训练 baseline，会走 `train / val / test`。
- `LLMTime` 和 `PromptCast` 是 prompt-based baseline，直接跑 `test split`，不训练参数。

## 1. LLMTime

实现对应：

- prompt 构造：[common.py](/disk/dengjiehui/Projects/TimeCAP/baselines/common.py)
- 运行入口：[run_prompt_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_prompt_baseline.py)

核心特点：

- 读取 `test split`
- 把完整多变量时间序列直接展开成文本
- 给出候选类别集合
- 调用外部大模型做单样本分类
- 用 `parse_label_text` 把文本答案映射回标签 id

```mermaid
flowchart TD
    A["选择数据集<br/>weather / finance / healthcare"] --> B["load_timecap_split(dataset, test)"]
    B --> C["逐条遍历 test 样本"]
    C --> D["build_llmtime_prompt<br/>- task summary<br/>- sequence length<br/>- candidate labels<br/>- 每个变量的完整观测序列"]
    D --> E["chat_completion<br/>- 规范化 API base<br/>- 组装 system/user messages<br/>- 可选 thinking.type<br/>- 重试请求"]
    E --> F["得到模型文本输出"]
    F --> G["parse_label_text<br/>文本标签 -> label id"]
    G --> H["记录 sample_id / y_true / y_pred / prompt / response"]
    H --> I{"是否还有样本"}
    I -->|是| C
    I -->|否| J["write responses.jsonl"]
    J --> K["classification_metrics"]
    K --> L["保存 metrics.json"]
```

这版实现里的输入不是“预测数值序列”，而是把 TimeCAP 的事件分类样本直接转成 prompt，所以它是 `LLMTime` 的 TimeCAP 分类适配版。

## 2. PromptCast

实现对应：

- prompt 构造：[common.py](/disk/dengjiehui/Projects/TimeCAP/baselines/common.py)
- 运行入口：[run_prompt_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_prompt_baseline.py)

核心特点：

- 同样只跑 `test split`
- 但 prompt 风格更像“领域专家任务描述 + 结构化指标说明”
- 按不同领域显式写出阈值、任务背景、变量含义
- 同样靠大模型直接输出离散类别

```mermaid
flowchart TD
    A["选择数据集"] --> B["load_timecap_split(dataset, test)"]
    B --> C["逐条遍历 test 样本"]
    C --> D["build_promptcast_prompt<br/>- 领域化 system prompt<br/>- 按任务模板组织 user prompt<br/>- 写清阈值与预测目标<br/>- 把序列格式化为可读文本"]
    D --> E["chat_completion<br/>调用外部 LLM API"]
    E --> F["得到文本预测"]
    F --> G["parse_label_text<br/>按 label aliases 匹配类别"]
    G --> H["累计预测结果与原始响应"]
    H --> I{"是否还有样本"}
    I -->|是| C
    I -->|否| J["write responses.jsonl"]
    J --> K["classification_metrics"]
    K --> L["保存 metrics.json"]
```

和 `LLMTime` 的主要区别不是“后处理逻辑”，而是 prompt 构造方式：`PromptCast` 更强调自然语言任务设定和领域解释，`LLMTime` 更强调直接把多变量历史序列作为观测上下文给模型。

## 3. GPT4TS

实现对应：

- 训练入口：[run_gpt4ts_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_gpt4ts_baseline.py)
- 模型结构：[gpt4ts_model.py](/disk/dengjiehui/Projects/TimeCAP/baselines/gpt4ts_model.py)
- 训练循环：[train_utils.py](/disk/dengjiehui/Projects/TimeCAP/baselines/train_utils.py)

核心特点：

- 读取 `train / val / test`
- 把时间序列切成 patch
- 送入 GPT2 backbone
- 仅微调部分 GPT2 参数和分类头
- 按验证集 early stopping，最后在测试集评估

```mermaid
flowchart TD
    A["选择数据集"] --> B["load_timecap_split(train / val / test)"]
    B --> C["构造 DataLoader"]
    C --> D["初始化 GPT4TSClassificationAdapter"]
    D --> E["时间序列 patch 化<br/>ReplicationPad1d + unfold"]
    E --> F["DataEmbedding<br/>把 patch 映射到 d_model"]
    F --> G["GPT2 backbone<br/>仅保留前 gpt_layers 层"]
    G --> H["激活 + flatten"]
    H --> I["LayerNorm + Dropout"]
    I --> J["Linear 分类头"]
    J --> K["fit_classifier<br/>train on train split<br/>early stop on val split"]
    K --> L["加载 best_state"]
    L --> M["evaluate on test split"]
    M --> N["保存 config.json / metrics.json / predictions.npz / model.pt"]
```

当前实现里，GPT2 不是全量训练：

- `ln` 和 `wpe` 相关参数可训练
- 其余 GPT2 参数冻结
- 分类头和输入 embedding 层前部适配层参与训练

## 4. Time-LLM

实现对应：

- 训练入口：[run_time_llm_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_time_llm_baseline.py)
- 模型结构：[time_llm_adapted.py](/disk/dengjiehui/Projects/TimeCAP/baselines/time_llm_adapted.py)

核心特点：

- 读取 `train / val / test`
- 冻结底层 LLM
- 从时间序列提取统计提示信息
- 用 patch embedding + reprogramming 把时间序列映射到 LLM token 空间
- 将“文本 prompt embedding”和“时间序列 embedding”拼接后送入 LLM
- 最终接分类头输出事件标签

```mermaid
flowchart TD
    A["选择数据集"] --> B["load_timecap_split(train / val / test)"]
    B --> C["构造 DataLoader"]
    C --> D["初始化 TimeLLMClassificationAdapter"]
    D --> E["冻结底层 LLM<br/>GPT2 / BERT / LLAMA"]
    E --> F["输入时间序列先做 Normalize"]
    F --> G["从序列计算统计摘要<br/>min / max / median / trend / top-5 lags"]
    G --> H["把统计摘要写成 prompt 文本"]
    H --> I["Tokenizer -> prompt embeddings"]
    F --> J["PatchEmbedding<br/>把时间序列切成 patch token"]
    J --> K["mapping_layer<br/>从 LLM 词表 embedding 压缩出 source embeddings"]
    K --> L["ReprogrammingLayer<br/>把时间序列 patch 投影到 LLM 表示空间"]
    I --> M["拼接 prompt embeddings + reprogrammed patch embeddings"]
    L --> M
    M --> N["送入冻结 LLM"]
    N --> O["取最后 patch 对应的 hidden states"]
    O --> P["reshape + flatten"]
    P --> Q["LayerNorm + Dropout + Linear 分类头"]
    Q --> R["fit_classifier<br/>train on train split<br/>early stop on val split"]
    R --> S["加载 best_state"]
    S --> T["evaluate on test split"]
    T --> U["保存 config.json / metrics.json / predictions.npz / model.pt"]
```

这版 `Time-LLM` 在当前仓库里不是单纯“LLM 给 embedding”，而是：

- 文本 prompt 是一部分输入
- 时间序列 patch 经过 `ReprogrammingLayer` 进入 LLM 空间
- LLM 输出后的隐藏状态再接分类头
- 所以它是一个真正参与预测的 trainable encoder-classifier

## 方法差异总览

| 方法 | 是否训练 | 用到的 split | 大模型角色 | 最终输出方式 |
|---|---|---|---|---|
| `LLMTime` | 否 | `test` | 直接回答分类标签 | 文本标签解析 |
| `PromptCast` | 否 | `test` | 直接回答分类标签 | 文本标签解析 |
| `GPT4TS` | 是 | `train/val/test` | GPT2 作为时序 backbone | 分类头 logits |
| `Time-LLM` | 是 | `train/val/test` | 冻结 LLM + reprogramming | 分类头 logits |

## 一句话理解

- `LLMTime`：把时间序列全文本化，直接问大模型。
- `PromptCast`：把任务写成更强的领域提示模板，再问大模型。
- `GPT4TS`：把时间序列切 patch 后送进 GPT2 backbone 做监督分类。
- `Time-LLM`：把“统计 prompt + 重编程后的时序 token”一起送进冻结 LLM，再接分类头。
