# TimeXL 运行流程图

图文件：

- [timexl_runtime_flow_cn.svg](/disk/dengjiehui/Projects/TimeCAP/artifacts/diagrams/timexl_runtime_flow_cn.svg)

这张图对应你当前仓库里的实际实现，而不是论文里的抽象版本。图中已经标了当前会被调用到的具体模型：

- Weather `weather_hs/weather_ny/weather_sf`：`/disk/dengjiehui/Projects/TimeCAP/encoder/bert-base-cased`
- Finance `finance_sp500/finance_nikkei`：`/disk/dengjiehui/Projects/TimeCAP/all-mpnet-base-v2`
- Healthcare `healthcare_positive/healthcare_mortality`：`/disk/dengjiehui/Projects/TimeCAP/encoder/bert-base-cased`
- Agent API LLM：`.env` 里的 `MODEL_ID=glm-4.5-air`

说明：

- 严格来说，`bert-base-cased` 和 `all-mpnet-base-v2` 在这里承担的是文本编码器角色，不是生成式 LLM
- 真正负责 prototype prediction / reflection / refine / final prediction 的生成式 LLM，是 `glm-4.5-air`

关键代码入口：

- [run_timexl_full_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_timexl_full_baseline.py)
- [run_timexl_baseline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/run_timexl_baseline.py)
- [timexl_agent_pipeline.py](/disk/dengjiehui/Projects/TimeCAP/baselines/timexl_agent_pipeline.py)
- [dataset_config.py](/disk/dengjiehui/Projects/TimeXL/dataset_config.py)
- [.env](/disk/dengjiehui/Projects/TimeCAP/.env)
