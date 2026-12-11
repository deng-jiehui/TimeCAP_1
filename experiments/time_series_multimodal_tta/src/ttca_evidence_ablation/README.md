# TimeCAP 查询预测模块

七项时间序列任务按预测时点查询领域信息。天气接入前一日的 GFS MOS，金融取当时已经收盘的波动率指数，流感任务读取当时已经发布的监测记录。对于站点次日中等或更强降雨的目标，按独立校准期选定的规则使用日级或六小时分类器，缺少合格预报的样本交回原 v1。

| 入口 | 用途 |
|---|---|
| [timecap_station_agent.py](timecap_station_agent.py) | 最终预测入口，支持原七任务、站点降雨和离线回放 |
| [timecap_evidence_agent.py](timecap_evidence_agent.py) | 按任务、时点查询信息并记录来源与快照 |
| [timecap_context_v1.py](timecap_context_v1.py) | 历史案例检索和 v1 判决 |
| [timecap_agent_station_fusion.py](timecap_agent_station_fusion.py) | 站点分类器拟合与四时段概率合并 |
| [timecap_agent_experiment.py](timecap_agent_experiment.py) | 原七任务的训练、校准、预测封存和测试计分 |
| [timecap_agent_station_experiment.py](timecap_agent_station_experiment.py) | 站点实验的预检、拟合、预测封存与配对评估 |
| [verify_timecap_station_agent.py](verify_timecap_station_agent.py) | 核对部署预测与封存结果 |

## 环境与快速检查

研究环境使用 Python 3.11，从仓库根目录运行以下命令。五项快速检查使用合成输入，覆盖时点约束、分领域取数和站点回退。

```bash
cd experiments/time_series_multimodal_tta/src/ttca_evidence_ablation
python -m pip install -r requirements.txt
export PYTHONPATH=".:..:../fnspid"
python timecap_station_agent.py --help
python -m unittest -v test_timecap_station_agent \
  test_timecap_context_v1.TimeCAPContextTests.test_release_times \
  test_timecap_evidence_agent.QueryTests.test_finance_sees_only_prior_closes \
  test_timecap_evidence_agent.QueryTests.test_clinical_vintage_and_gap
```

## 实验回放

完整回放需要原项目的数据、三个训练种子的编码器、Qwen3 文本向量模型、案例库、历史预报快照和已封存的运行档案。在项目的 `experiments/time_series_multimodal_tta/runs_timecap_ttca/` 下恢复相应目录。站点基线复用的同期四任务计划来自 `timecap_later_four_k32_w075_2024w40_seed2026/plan.json`。原七任务案例库和查询包来自 `timecap_context_v1_k32_w075_seed2026`。重建大模型回复还需要本地服务配置。

原七任务用 `timecap_agent_experiment.py` 依次执行 `preflight`、`fit`、`seal-select`、`score-select`、`seal-test`、`score-test`。站点实验用 `timecap_agent_station_data.py` 准备训练与校准数据，用 `timecap_station_embeddings.py` 构造校准期 v1 对照，再经 `timecap_agent_station_experiment.py fit` 锁定各站模型。测试阶段先准备输入并生成对照，再执行 `seal` 和 `score`。训练、校准和测试共用同一实验输出目录。

原官方测试的 1,782 条冻结分类在最终版本的默认路由上逐条保持一致。独立站点测试与同期四项已封存任务组合评估时，七任务等权 Macro-F1 从 58.43% 升至 63.55%，配对差值为 +5.12 个百分点，95% 区间为 [+3.59, +6.71]。该组合评估使用站点实测降雨标签。三城漏报从 20 次增加到 48 次。
