# 让 9B 自己总结检索经验，并检查读数的变化方向

[研究结论](../../../../../research/decoder/timecap-event-change7.md) · [前置筛查](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/screen/baseline.csv) · [时点与可用性](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/eligible/uses.csv) · [材料分配](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/assignments.json) · [冻结方案](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/protocol.json) · [封存输出](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/sealed/complete.json) · [结果校验](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/complete.json)

仅用七项原训练开头的 669 个时点。在 [上游实验](../event_window7/README.md) 中这段用于拟合，以下只是顺序开发。390 个时点建立既有背景预测，129 个时点计算经验，再对 136 个更晚时点预测。两个边界每项各留一个间隔。七项对照使用相同样本、9B 版本、输入摘要、基础预测、可用时钟、候选库和阅读预算。固定背景组不读外部记录。所有涉及设备的命令执行前检查物理卡，模型加载前再检查一次，限本机空闲的 RTX 3090。

## 检索与消融

- `early_base.py` 读取原训练前缀，只在早期经验段检查技能。保留边缘分布的置换检验取 10,000 次。只有纽约在前置及两种分类规则下通过。历史建议只使用通过的样本。六项负对照不参与方案选择。
- `collect_*.py`、`earlier_news.py` 与 `change_library.py` 记录原站响应、正文片段与可用时间。原始正文留在本地研究缓存。临床监测图保留两种视图和误差范围。区间上下限不解释为前后变化。
- `change_cases.py` 对已有阅读记录计算布里尔损失减少量。每一类和每一来源先按时点取平均。不同类可来自同一时点。其余脚本用同一冻结模型生成经验、复查净得失并提出自由文本问题。模型不更新权重。模型提出的小时或天数可以触发新的截止前累计，停搜与解析失败都有原样回退。
- `automatic` 使用任务及摘要自动匹配。`historical` 再按过去阅读的净收益排序。`calendar` 在此基础上优先有明确生效区间的材料。`unaided` 没有经验提示，`informed` 加入 9B 的初次总结，`revised` 改用核对总得失后的总结，`ledger` 再显示来自早期的实际得失。`given` 和 `partner` 让普通与历史反馈自动共享主自主组的时间窗及停搜决定。
- 以上九种路线在同一条返回记录上比较五种读法。`raw` 使用正文阅读相对空材料的对数概率差。`title` 保留标题、来源、种类、时间和适用范围等，遮蔽正文。`content` 用正文相对标题的差。`net` 把结构化更新与前值保持不变比较。`mirror` 取真实顺序与反向顺序之差的一半。后两种对普通文字仍用正文相对标题的差。没有成对读数或数值不变就精确回退。反向与不变读数仅作受控计算，没有入库。统一将对数差乘 0.5，限制任意两类的相对赔率变化不超过 3 倍。
- `goal_checked` 与 `auto_checked` 使用同一自主问题来核验材料。`only_prose` 与 `only_numbers` 在阅读前限制候选种类。`without_prose` 和 `without_numbers` 保留同一选文，阅读后移除相应增量。`no_expansion` 用旧库与默认窗口重放相同查询，不能完全隔离新库作用。`no_record` 完全关闭外部修正。`_balanced` 保持概率，使用上游固定的类别平衡分类规则。
- 全库长文按段建索引，检索可以用全文。同一记录最终进入预测器的片段由固定任务描述选择，最多 1,700 字符，各种检索方法共享。每个检索组最多读取一条实际记录。主自主组额外生成查询，核验和成对读法也需要额外计算，阅读预算一致不代表算力相同。

## 核查

当前副本仅需 `bash ../event_delta7/run.sh "$PWD/recovery/restore.py" verify`，不会重新加载评分标签或启动 GPU。各组与逐任务的[指标](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/metrics.csv)、[逐种子结果](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/seeds.csv)、[配对差值](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/paired.csv)、[回退](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/audit.csv)、[提问](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/requests.csv)、[材料响应](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/counterfactual.csv)、[阅读记录](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/reads.csv)、[跨组变化](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/changes.csv) 与 [逐项投票](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/results/matched.csv) 均纳入校验。三个训练种子各自计分，结合 20,000 次日历时间块抽样。长度 8 为主，4 和 16 评估敏感性。精确 McNemar 检验针对多数票正确性。

9B 已保存 1,162 个新输入的输出，首轮读取程序直接比较内存里的种子元组和 JSON 数组时中止。保留了原始报错。[兼容入口](recovery/restore.py)只把三个训练种子的元组转成 JSON 的数组类型，同时核对完整参数、任务键集和输入输出哈希。[恢复凭据](../../../runs_timecap_ttca/timecap_event_change7_qwen35_9b_h64_b2_tok48_s2022-26/conditional/serialized.json)记录程序、原始输出和冻结方案。没有覆盖原数据或再次推理。

复现需父实验的签名文件、模型与采集快照。以下顺序仅供全新隔离副本，已有目录不要重复运行。示例用物理 0，对应逻辑 2。换用物理 1 时传入 1，由脚本映射到逻辑 3。下载器只针对明确的公开网页，原站可能变化。优先核对快照哈希。

```bash
set -euo pipefail
bash run.sh early_base.py
bash run.sh collect_official.py
bash run.sh collect_texts.py
bash run.sh collect_charts.py
bash run.sh collect_more.py
bash run.sh earlier_news.py
bash run.sh change_cases.py
bash run.sh change_library.py
bash run.sh change_request.py --physical=0
bash run.sh lesson_review.py --physical=0
bash run.sh experience_prompt.py --physical=0
bash run.sh change_vectors.py --physical=0
bash run.sh change_model.py prepare
bash run.sh change_audit.py
bash run.sh change_scores.py dry
bash run.sh change_scores.py design
if ! bash run.sh change_model.py infer --physical=0; then
  bash ../event_delta7/run.sh "$PWD/recovery/restore.py" read
fi
for phase in freeze simulate assess verify
do
  bash ../event_delta7/run.sh "$PWD/recovery/restore.py" "$phase"
done
```
