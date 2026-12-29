# 智能体什么时候值得提出另一条查询

[实验记录](../../../../../research/decoder/timecap-event-release7.md) · [登记配置](../../../runs_timecap_ttca/timecap_event_release7_qwen35_9b_h64_b2_tok48_s2022-26/configuration.json)

## 时间边界和复用

这个扩展在[第一轮](../event_stream7/README.md)的基础上进行。沿用相同的七项、Qwen3.5-9B、常规背景、预测器、数值和正文读法。新增的 375 个时点取自早前 event_free7 的校准段，曾被看过。它们只能提供描述性的时间回放。不能据此宣称新测试胜出。

`windows_release.py` 跳过中间已复核的 231 个时点。模型只读取之前的拟合与校准前缀。`frame.py` 将间隔段的输入隐藏，冻结固定背景的概率和分类。训练阶段在 272 个较早时点补算相同格式的查询，每一条只能看到已经公布结果的案例。沿用第一轮 221 个校准时点的查询，逐一检查原提示词与缓存摘要。数值证据能复用时直接核对并读取。程序没有旧 382 个复核样本或原 1,782 个目标的答案入口。

## 对照如何工作

- `offer.py` 为相同截止时间和候选库提供七种非生成式对照，覆盖问题、历史摘要、语义排序、来源反馈、预期收益以及组合排序。只用早期允许校准的纽约和休斯敦，在宏 F1 和 AUROC 的均值上选出统一自动参照。诊断阶段保留其余全部对照。自动参照和一个候选方法重合，不能算独立的两份证据。
- `requests9.py` 复用第一轮的反例查询提示。模型根据历史、预测分布、不同决策和旧案例自主生成文本。没有预设的搜索动作列表。实际搜索在经过发布时间检查的离线档案中完成。
- `opportunity.py` 先根据相似历史里两条路线各自带来的概率损失下降，估计当前是否值得发起搜索。至少有两份候选、且以往相对收益为正时才调用。再使用两个来源在同一历史时点都出现过时的平均差，决定换不换掉自动检索排第一的资料。第二步只比较来源，不读取当期资料数值。只有单独开关的两组、两步都开的组、每次都搜索的组和同样两步的非生成式组全部在内。
- 两组均使用同一个单条读取预算。每个时点只接纳一条材料。离线回放为了构造“每次都搜索”的对照，物理上会生成全部时点的查询。表中“按策略会调用”是回放计数，不是实际节省的算力。
- `release_effect.py` 用数值历史可比分位和正文段落匹配计算有界修正，固定上轮的 0.5 修正强度。如果两步开关决定不换材料，则概率逐项等于自动参照。移除全部内容的对照必须逐项等于固定背景。
- `announcements.py` 和 `releases.py` 处理发布时间可核实的历史资料。新增临床检测与死亡占比的周度变化只比较相邻报告期。PDF 列合并需同时满足本期及累计比率，附表末行必须与刊期相符。机场预报只比较同时覆盖的六小时时段。解析器适配原始格式，检索、选择与概率修正规则跨任务共用。
- `protocol_release.py` 登记代码、分割、资料、校准、自动参照和比较项目。`grade_release.py` 只在整组预测冻结后读取已登记的那段训练标签，跳过此前的复核时点，完成一次配对评价。与第一轮一样使用三个训练种子，9B 单次确定性生成，20,000 次配对时间块重采样和精确 McNemar 检验。

## 只读复查

在本目录运行。两个命令只校验已有文件，不会打开目标答案。

```bash
bash run.sh protocol_release.py verify
bash run.sh grade_release.py verify
```

## 从独立工作副本复现

依赖上一轮的冻结产物、历史数据缓存和本地权重，Python 包见 `requirements.txt`。原始附件和正文不重复提交。需要完全一致的历史版本时须使用本机带取得时间和摘要的原始快照，公开网页可能变化。输出根目录为 `runs_timecap_ttca/timecap_event_release7_qwen35_9b_h64_b2_tok48_s2022-26`。已有评分目录只用上述校验命令。新工作副本应保留上一轮路径，第二轮输出目录为空。

始终先检查物理卡和占用。ustc 的物理 0、1 仅对应逻辑 2、3，本目录只接受物理编号。以下单卡示例使用空闲的物理 0。等待空闲时可以先处理 CPU 步骤。CPU 任务单线程运行。

```bash
set -euo pipefail
bash run.sh windows_release.py
bash run.sh frame.py
bash run.sh tables.py
bash run.sh supplement.py air
bash run.sh supplement.py weekly
bash run.sh supplement.py press
bash run.sh later_editions.py
bash run.sh published.py
bash run.sh later_radar.py
bash run.sh release_index.py added public wire maps seal
bash run.sh release_vec.py
bash run.sh encode_changes.py state --physical=0
bash run.sh local_history.py
bash run.sh requests9.py cal
bash run.sh requests9.py practice --physical=0
bash run.sh encode_changes.py practice --physical=0
bash run.sh encode_changes.py initial_events --physical=0
bash run.sh release_effect.py practice cal
bash run.sh offer.py
bash run.sh qualify.py
bash run.sh grade_release.py simulate
bash run.sh protocol_release.py register
bash run.sh requests9.py later --physical=0
bash run.sh encode_changes.py later_events --physical=0
bash run.sh encode_changes.py later --physical=0
bash run.sh release_effect.py later
bash write_panel.sh
bash run.sh grade_release.py assess
```

`write_panel.sh` 仅把日志里的 NumPy 布尔值转换为等值的 Python 布尔值，对每条记录逐字段核对 JSON 往返一致。变更记载在 `storage.json` 中，登记的预测与评分代码保留原校验值。

## 产物

`inventory/coverage.csv` 给出事件覆盖，`calibration/automatic.csv` 给出七个自动对照的校准结果，`frozen/complete.json` 记录全部预测与轨迹签名。`comparison/` 下的 `metrics.csv`、`seeds.csv`、`paired.csv` 包括每项结果、七项均值与不确定性。`calls.csv`、`audit.csv`、`changes.csv`、`reads.csv`、`matched.csv` 分别记录查询、回退、组间变化、读取和逐样本匹配。
