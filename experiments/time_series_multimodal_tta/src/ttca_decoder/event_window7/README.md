# 按实际问题查找外部观测与发布记录

[完整分析](../../../../../research/decoder/timecap-event-fact7.md) · [需求登记](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/scope.json) · [补充设计](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/plan.json) · [预测凭据](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/frozen/complete.json) · [联合汇总](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/calibration/complete.json)

## 研究问题

同一问题可用不同类型的证据回答。新闻报道了发生的事，正式预测还涉及适用时间，原始观测要先确认实际覆盖了多少小时。保留[主实验](../event_fact7/README.md)冻结的 9B 首问和基于目录的自由改写，允许查询中的过去时长直接决定取数窗口。新材料不会倒过来改变已经生成的查询。旧库空时没有改写，使用当时已写出的首问。主实验和补充组都属于原训练期开发。旧复核及原论文测试答案不参与。

1. `statements.py` 在[美联储发布目录](https://www.federalreserve.gov/newsevents/2019-speeches.htm)核对日期，保存讲话全文。日本内阁府使用[首次](https://www.esri.cao.go.jp/en/sna/data/sokuhou/files/2019/qe191/pdf/gaiyou1911_e.pdf)和[修订](https://www.esri.cao.go.jp/en/sna/data/sokuhou/files/2019/qe191_2/pdf/gaiyou1912_e.pdf)文件首页的季度与年化增速，人工抄录，程序对照[原始发布日历](https://www.esri.cao.go.jp/en/sna/data/sokuhou/files/2019/toukei_2019.html)及链接。仅有日期的材料按照当日 UTC 零点加 36 小时接入。每个预测时点只纳入过去 14 天的这些发布，多个版本的同一数值系列保留当时最新版本。卫生周报补上未能组成前后差的最新单期记录，不从比例反推人数。
2. `meters.py` 用[历史机场报文](https://mesonet.agron.iastate.edu/request/download.phtml)的逐小时降水读数构造查询要求的时长。每个站每个 UTC 小时只取最后一个有效读数，完整小时结束后保留 30 分钟发布余量，相邻读数与一小时的差不能超过 10 分钟。缺项的站不计，微量与可测降水分开。显示每站起止时间与报告数，比较前一窗口时仅在完整配对的站间计算。机场局地观测不能代表全市，最新观测与预测时点有时间差。存档不保证还原当时所有延迟与事后更正。
3. `window_bank.py` 生成按预测时长取数与按自由查询取数的视图。新视图由 `first_request.py` 补上原库无候选、只有首问的情况。两个原始请求包含过去 12 小时，因此最终用两条新增记录取代这两处的默认 24 小时记录。两版共用所有其他材料。旧清单保留作审计，最终选文以冻结的 `docs` 和[逐条记录](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/calibration/reads.csv)为准。
4. `window_vectors.py` 用独立副本，只为新增文本计算本地 Qwen3-Embedding-0.6B 向量。`window_routes.py` 沿用主实验混合排序、材料发布时间与任务背景。每组至多读一条，仍按原问题抽取一段。来源适配器解释公开字段，七项使用同一套排序、采纳和预测规则。生成请求与核验有额外成本。
5. `window_model.py` 按整个输入及模型版本复用已有缓存。`window_forecasts.py` 对 272 个较早练习时点计算每组预测修正与真实残差的内积，除以修正平方和，限定在 0 至 1。按任务、训练种子、路线分别拟合。历史修正全零则系数为 0。该试验只允许缩小原有修正。另有两组分别用较早练习期的平均布里尔损失改善值决定采用哪条路线。均在看本轮 221 个校准结果之前冻结。
6. `joint_score.py` 先检查两份预测中 9 个共享对照的文档、判定、概率、分类和样本顺序完全一致。第一份调用现有评分函数，第二份复用内存中的同一批校准标签。主比较使用各自预登记的比较族校正，不覆盖整个研究历程的多次尝试。固定预测的三种子均值、样本标准差、主块长 8 及敏感性块长 4 和 16、20,000 次配对重采样、精确 McNemar 检验均沿用主实验。没有供原论文测试使用的入口。

## 对照的区别

| 配置 | 作用 |
|---|---|
| `regular`、`auto`、`strong`、`clock`、`agent` | 复用主实验固定背景、普通自动、历史反馈自动、自由改写以及加核验组 |
| `new_auto`、`new_strong` | 补充库，按预测时长取数，分别用普通或历史反馈自动排序 |
| `given_auto`、`given_strong` | 自动组共享智能体指定的时长，仍用自动搜索词 |
| `clock_default`、`clock_dynamic` | 用相同的智能体自由查询，分别按预测时长或按查询取数，命中后直接读 |
| `proof_default`、`agent_dynamic` | 增加适用期检查和 9B 对具体请求的回答性核验 |
| `check_auto`、`check_strong` | 自动组共享时长、时间过滤及智能体提出的核验问题，按自动方法选择材料 |
| `direct_fixed`、`direct_given`、`direct_asked` | 前两组有累计量便读，缺失时回自动。后一组只有查询明确询问量时优先读累计量，否则用智能体选文 |
| `meter_default`、`meter_dynamic`、`meter_trigger` | 分别只用固定时长、查询时长、明确询问量时的累计记录。无对应材料退回固定背景 |
| `agent_title_window`、`agent_no_data` | 保持选文与核验，只给最终预测器标题、来源、种类、可用时刻、适用期等信息，或完全取消正文增量 |
| `_credit`、`two_auto`、`auto_and_agent` | 仅使用较早的练习期来缩小修正，或在两种自动方法之间及自动与自主之间选路线 |
| `_balanced` | 使用与原基线相同的历史类别平衡规则代替最大概率分类 |

## 复核与复现

现有目录只运行 `bash run.sh joint_score.py verify`。统计见[各任务结果](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/calibration/metrics.csv)、[配对区间](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/calibration/paired.csv)、[采用与回退](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/calibration/audit.csv)、[逐项变化](../../../runs_timecap_ttca/timecap_event_window7_qwen35_9b_h64_b2_tok48_s2022-26/calibration/changes.csv)。原始正文保存在本地研究缓存中。复现需要原始输入快照、模型权重及父实验归档。早期文件含技术检查失败日志，冻结凭据与最终校验结果决定是否完成。

下列顺序仅用于隔离的全新工作副本。先按上游说明冻结主实验。每次启动 GPU 命令前核实物理卡型号、空闲显存、利用率及计算进程。示例使用空闲的物理 0，对应逻辑 2。物理 1 对应逻辑 3。加载器再次校验实际型号和映射。

```bash
set -euo pipefail
bash run.sh statements.py
bash run.sh meters.py
bash run.sh window_bank.py
bash run.sh window_vectors.py --physical=0
bash run.sh first_request.py
bash run.sh window_vectors.py --physical=0
bash run.sh window_routes.py
bash run.sh window_model.py allocate
bash run.sh window_model.py infer --physical=0
bash run.sh joint_score.py lock
bash run.sh joint_score.py freeze
bash run.sh joint_score.py simulate
bash run.sh joint_score.py joint
bash run.sh joint_score.py verify
```
