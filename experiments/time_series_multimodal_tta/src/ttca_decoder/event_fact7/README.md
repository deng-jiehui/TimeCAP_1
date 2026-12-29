# 先查证具体的事实，再修正预测

[研究说明](../../../../../research/decoder/timecap-event-fact7.md) · [事前设计](../../../runs_timecap_ttca/timecap_event_fact7_qwen35_9b_h64_b2_tok48_s2022-26/design.json) · [基础预测器检验](../../../runs_timecap_ttca/timecap_event_fact7_qwen35_9b_h64_b2_tok48_s2022-26/screen/baseline.csv) · [库存与覆盖](../../../runs_timecap_ttca/timecap_event_fact7_qwen35_9b_h64_b2_tok48_s2022-26/inventory/coverage.csv)

## 实验范围

只用原始训练期更早的 272 个练习时点学习查询的历史收益。221 个校准时点曾用于旧方案开发，只能说明这段历史的表现。两段时间按任务顺序排列，沿用上一轮的间隔和种子。没有复核或原测试阶段。`replay_check.py` 单独审计前次已冻结的 375 个时点，仅读取已存档的查询、预测与轨迹，结果没有进入本目录任何预测器。

本轮沿用前两轮的固定常规背景、三个训练种子和基础预测概率。开发前继续使用每项 10,000 次保持预测边缘分布的置换检验，只有纽约和休斯敦两项可用于筛选，其余按事先确定的方法报告。不能根据七项同一次校准分数反复改模型再宣称通过了验证。

## 流程和预算

1. `archives.py` 对美国贸易代表办公室的目录和原文日期做交叉检查，经济调查以报告标题和同版附件核对发布日期。只有发布日期的报告保守地按当天零点加 36 小时计。`measurements.py` 解析认证的机场降水变化、卫生周报死亡占比与同期流行阈值之差、特定病例通知。`newsroom.py` 查找原始地区天气讨论里明确提到调整降水预报的文字。地区材料没有给出可核实的适用时段时，不授予预报时段重叠证明。具名实体和格式解析限于数据接入层。
2. `inventory.py` 与旧档案按正文去重，核对时间、地点、版本，保留原始正文及摘要。`index_facts.py` 在单独副本上复用原向量，只计算缺项。新闻及公告正文每块 384 个词元，相邻块重叠 48 个词元，末块覆盖至文末。结构化事件使用对应记录的展示字段。
3. 第一问复用此前逐时点由 9B 写出的反证查询。两种第二问分别从同一首问出发。`ask_facts.py` 提供历史、常规概率、第一命中条目的来源类型和当前可用目录。`clock_query.py` 另要求区分发布时刻和预报适用期。两者都能写任意搜索词并停止，没有固定的搜索动作表。模型输出只充当离线索引的普通文本，不能发起网络请求。两种方案的查询各自独立，实际部署不需要连续执行两次改写。
4. `catalog_search.py`、`source_choices.py` 和 `lookup.py` 使用相同截止时点、词项及语义排序、可用资料和一条阅读预算。文字证据从完整正文中按原始任务问题选一段，以 1,700 字符为上限。读取器看不到选文方法或生成词。相同记录共享同一份预测。检索和阅读预算与生成调用成本分别记录。
5. `claim_text.py`、`check_claims.py` 和 `claim_extras.py` 分别检查检索材料能否直接回答细化的请求，以及 9B 读到有无材料时各类别的相对支持度。固定模型为 Qwen3.5-9B，温度 0、top_p 1，生成种子 2026，查询最长 48 个词元。核验和分类只读取一个位置的候选字母概率。模型对正文的判断可能出错。
6. `evidence_response.py` 把有材料与无材料的对数概率差，按上轮固定系数 0.5 加到基线对数概率中。任意两类的赔率修正不超过三倍。缺失、拒绝与无内容都原样返回固定预测。另有一组根据练习期相似案例的概率损失变化选择阅读路线，也允许直接放弃。自动组以相同算法选择自动路线。`facts_plan.py` 登记设计及对照，复核之前各段校验值，绑定推理记录并冻结预测。`fact_scores.py` 执行一次内部校准汇总。各组共用三个训练种子、相同数据、相同时间块和精确 McNemar 检验。

## 关键组的含义

| 文件中的组名 | 实际运行的机制 |
|---|---|
| `regular` | 不读取事件，固定常规背景 |
| `auto`、`strong`、`paired`、`merged` | 普通自动、历史反馈自动、历史同场比较后的纯自动、问题与摘要两种排序合并 |
| `free`、`ground`、`clock` | 第一问、看到目录后的改写、强调两个时间的改写，选到就读 |
| `valid` | 时间改写，并对明确询问预报调整的请求先查适用时段 |
| `agent` | 再排除明确要求未来实测值的查询，读取后要求材料直接提供所问事实 |
| `same_strong`、`same_auto`、`same_paired` | 自动组得到完全相同的 9B 查询并核验其选文。用于隔离检索排序的价值 |
| `agent_title`、`agent_blank` | 保持核验决定，分别只用标题与元数据、完全不使用事件材料。前者只隔离最后的读法 |
| `adaptive`、`machine` | 使用练习阶段的历史损失变化，自主与自动分别选择是否采用及采用哪条路线 |
| `_core` 后缀 | 只在最终检索时移除新增来源，刻意保留已生成查询及其所见目录 |
| `_balanced` 后缀 | 使用相同概率与旧有的类别平衡决策规则 |

## 只读校验

在本目录运行以下命令。不会重新生成或打开校准目标。

```bash
bash run.sh facts_plan.py verify
bash run.sh fact_scores.py verify
bash run.sh replay_check.py
```

## 从独立工作副本复现

需保留前两轮冻结文件、早期历史输入、已取得的历史网页快照及本地模型。依赖见 `requirements.txt`。输入缓存根目录为 `/disk/dengjiehui/.cache/timecap-research`。本轮追加内容位于 `facts_v1`。原始文章不在仓库重复发布。若服务器网页已变化，以签名指向的快照为准。输出目录为 `runs_timecap_ttca/timecap_event_fact7_qwen35_9b_h64_b2_tok48_s2022-26`，实际已有评分目录只能做只读校验。

ustc 物理 0、1 分别通过逻辑 2、3 映射到单张 RTX 3090。启动前检查显存、计算进程、利用率和型号，加载前再次验证可见卡和 UUID。所有命令串行也可完成。下例假设两张指定卡分别空闲。每批向量使用独立进程，避免上一批的 CUDA 上下文阻止下一次加载。执行自动核验的后台实验仍须先通过空闲检查。

```bash
set -euo pipefail
bash run.sh archives.py
bash run.sh inventory.py stations media medical build
bash run.sh screen.py
bash run.sh proof_tests.py
bash run.sh index_facts.py catalogue --physical=0
bash run.sh ask_facts.py --physical=0
bash run.sh check_claims.py early --physical=1
bash run.sh clock_query.py --physical=0
bash run.sh fact_scores.py simulate
bash run.sh facts_plan.py design
bash run.sh index_facts.py grounded --physical=0
bash run.sh clock_vectors.py --physical=0
bash run.sh claim_extras.py run --physical=0
bash ../event_window7/run.sh receipts.py seal
bash ../event_window7/run.sh receipts.py simulate
```

`simulate` 使用合成标签进行程序检查。第一次只检验统计代码，第二次再加上逐样本匹配、时间、退回及格式检查。两步均不读取实际校准答案。

本轮使用[兼容入口](../event_window7/receipts.py)为已锁定的清单写入器补上 `clock_vectors.SUMMARY_QUERY` 导入。该入口不修改预测规则。请接着按[补充组流程](../event_window7/README.md)冻结另一份预测并联合汇总，勿提前单独评分。现有结果只需执行 `bash run.sh fact_scores.py verify`。
