# 双数值核验实验

对同一条真实事件，9B 能否区分“同时给出旧值和新值”与“只给出当前值”？这是一个受控的资料完整性测试。不会读取预测目标的标签，也不计算预测宏 F1。

[样本与方法登记](../../../runs_timecap_ttca/timecap_event_quote7_qwen35_9b_tok48_s2026/challenge.json) · [选中的 208 个字段](../../../runs_timecap_ttca/timecap_event_quote7_qwen35_9b_tok48_s2026/cases.csv) · [汇总](../../../runs_timecap_ttca/timecap_event_quote7_qwen35_9b_tok48_s2026/summary.csv) · [配对结果](../../../runs_timecap_ttca/timecap_event_quote7_qwen35_9b_tok48_s2026/paired.csv) · [逐例记录](../../../runs_timecap_ttca/timecap_event_quote7_qwen35_9b_tok48_s2026/pairs.csv) · [研究说明](../../../../../research/decoder/timecap-event-fact7.md)

## 如何测试

- 仅使用主实验 272 个较早练习时点。识别展示字段中明确给出前后两个不同数字的片段。每个时点选最近一条可用记录，同一发布时间由固定种子 2026 和条目标识决定。能构造题目的有 208 个时点。其余时点不适用于这个专门的测试，仍计入原预测实验。
- 首份材料是原始展示记录。第二份仅移除指定字段的前一个值及其连接词。提问、其他字段、标题、发布时间、目标对象与预测时点全部相同。不改变事件库中原始记录。两道题必须分别接受和拒绝才算这一对答对。
- `verdict` 沿用预测实验的核验提示，直接取“确实回答”“相关但信息不足”“无关或错配”三个首字母的概率。`citation` 使用同一个 Qwen3.5-9B，要求逐字摘出给定字段及两个读数，找不到则回答缺失。设置与主实验一致，确定性解码，上限 48 个词元。摘录需要额外生成，不能当成等成本方法。
- `direct` 直接判断，`offered` 只检查 9B 是否愿意摘录，`verified` 还要求摘录确实出现在可见记录中，字段之后同一分句内有两个数，不能拼接其他字段。运行时不向模型或核验函数提供隐藏的正确数值。`both` 再同时要求直接判断为可用。实验另外检查接受的摘录是否完整覆盖原字段，防止把多写两个数字当作正确。
- 统计表同时列出完整材料接受率、残缺材料误接受率和成对正确率。后者是完整题接受且残缺题拒绝的时点比例。配对时间块使用原练习段完整日历，再投影到可测的时点。主块长 8，并报告 4 与 16 的敏感性。20,000 次重采样与精确 McNemar 检验的比较对象均为直接判断。七项合计按样本计数，题目来自同一批原始资料，不能视作独立重复。
- 测试使用数据适配器整理后的结构化展示文本，只覆盖格式清楚的数值对。现有结构化字段也可以直接解析。该实验不能说明 9B 是处理这种固定格式的必要条件，不能外推到自由新闻中的复杂推断，更不能解释为最终任务精度提升。本次核验策略没有回写冻结的预测。

## 复核

在本目录运行 `bash run.sh report.py verify`。这一步只校验签名和产物。

独立复现需要保留 [event_fact7](../event_fact7/README.md) 的练习期库存、旧权重和一致的输入快照。新工作副本使用空的结果目录。先检查物理占用，ustc 只允许物理 0 或 1 对应的逻辑 2 或 3。下例选空闲的物理 1，加载前核实实际可见卡为 RTX 3090。

```bash
set -euo pipefail
bash run.sh report.py test
bash run.sh evidence_pairs.py
bash run.sh citation.py --physical=1 || bash ../event_window7/run.sh receipts.py quotes
bash run.sh report.py report
bash run.sh report.py verify
```

冻结后发现两项金融任务有两条完全相同的摘录输入。旧汇总断言误以为 832 次分配都有不同的输入。上面的[兼容入口](../event_window7/receipts.py)重新验证每一条任务、提示、缓存键与回答，要求 832 个分配全部存在，只把 830 个不同输入各计一次。它不触发推理。若文件损坏或缺失，校验会失败。详见[调用凭据](../../../runs_timecap_ttca/timecap_event_quote7_qwen35_9b_tok48_s2026/calls.json)。
