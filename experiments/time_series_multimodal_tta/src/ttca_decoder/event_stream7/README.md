# 自主搜索外部事件与新闻

本目录只研究一个问题。当常规背景、基础预测和读取预算都相同时，让 9B 根据当前的不确定性自己写搜索词，能否提高七项等权宏 F1？

[冻结方案](../../../runs_timecap_ttca/timecap_event_stream7_qwen35_9b_h64_b2_tok48_s2022-26/plan.json) · [完整结果与解释](../../../../../research/decoder/timecap-event-stream7.md)

## 数据边界

沿用上轮训练前缀的 1,135 个时点，按时间顺序分为 669 个拟合、221 个校准、231 个内部复核，另隔离 14 个边界时点。每个任务的前两段各留出最后一个时点，最后一段的答案只在预测全部固化后打开。模型拟合、相似案例、查询经验只能用预测窗口已经结束的样本。这个前缀曾用于旧方法拟合，不能充当外部独立验证。代码没有为原论文测试集提供评分入口。

- `stream_base.py` 复用统一密度预测器和每项已经固定的两种背景输入。两种输入不参加本轮选源。初筛依据校准段的 κ 置换检验，只有纽约与休斯敦用于选择参数。校准后的基础分类器另作复查，初始范围保持不变。
- `records.py`、`build_bank.py`、`observed.py` 统一记录发布时间、目标、有效期、原始出处与正文摘要值。不同来源有各自的解析器，后续检索和预测器共用。排除例行材料和已被用作常规背景的同源预报。市场衍生数据可能仍有信息重合。
- `passages.py` 将全部新闻及公告按 384 个词元分块，重叠 48 个词元，校验每个段落字符区间与原文，覆盖到文末。模型为本地 Qwen3-Embedding-0.6B。索引可离线预建，每次只在截止前可见的候选上计算相关度，词频统计也仅使用当时的候选。
- `action_counter.py` 结合两种决策和已完成训练案例，请 Qwen3.5-9B 生成一条可检验的自由文本查询。`action_branch.py` 是最多二读的附加实验，读过首条的标题及展示片段后决定停止或追问。搜索范围为历史档案，未调用实时互联网。
- `experience.py`、`action_lesson.py`、`action_refine.py` 实现扩展实验。先回放每条训练证据造成的概率误差变化，再由 9B 总结经验。自动检索的 `direct_credit.py` 也能读取同一批历史奖惩。这里更新案例和文字经验，不更新 9B 权重。
- `expanded.py` 在整篇正文计算词项匹配，再结合查询特有的语义方向与时效。常规自动组使用问题和历史摘要，强自动组可利用训练期反馈。每次检索只打开一条当期记录，另有独立的两条预算对照。打开记录数匹配不等于计算量相等。
- `analogs.py` 在相同历史背景的近邻样本上比较加入事实前后的类别分布，数值事实按历史经验分位匹配。正文组的 `body_evidence.py` 用问题定位命中文章中的段落，再与此前同类材料匹配。当前文档与历史案例同文时从历史库排除，一份旧文仅记首次可见的时点。数值主组遇到纯文字原样回退。没有独立对比时保留基线概率，非零修正的任意两类赔率倍数限制在 1/3 到 3。
- `confirmation.py` 固化六个主要配对、其余机制对照、超参数和文件指纹。`freeze_panel.py` 在统一评分前按任务落盘所有预测、命中文档、原因和正文区间。运行期间严禁修改已登记代码、分割、候选或选择规则。
- `score_panel.py` 复用原配对统计模块。三个训练种子为 2022、2024 和 2026。9B 采用温度 0、top_p 1、种子 2026、最多 48 个生成词元，不把确定性生成当重复实验。每个任务先算三个种子的指标，再等权汇总七项。联合日期分块重采样 20,000 次，主块长 8，另列 4 和 16。精确 McNemar 以种子多数票的逐样本对错计算。三类恰好各一票时沿用首个种子的决定。

## 只读核查已有实验

在本目录调用以下命令。使用已安装的 TimeCAP38 环境和项目内的依赖路径。复核时无需 GPU，不读取答案。

```bash
bash run.sh freeze_panel.py verify
bash run.sh score_panel.py verify
```

`plan.json` 记录配置和初始文件校验值。`freeze/complete.json` 记录七项预测和查询的校验值。`assessment/complete.json` 记录指标表的校验值。输出表中 `equal7` 为等权汇总，`paired.csv` 的正差表示左侧组更高。AUROC 缺类时留空，固定类别宏 F1 包含未出现的目标类别。不得在相同留出段上继续调参。

## 在独立的空输出目录复现

以下步骤用于说明完整依赖顺序。请保留当前冻结目录。复现需要仓库中旧方案的不可变前缀、已下载的权重和历史档案。历史网页会变动，原始快照与下载回执存放于本机缓存 `/disk/dengjiehui/.cache/timecap-research/`，旧正文位于 `fulltext_v1`，本轮补充位于 `stream_v1`。仓库不重复分发原始文章与模型。运行前检查旧快照和路径，另用独立工作副本。依赖见 `requirements.txt`。

在 ustc 上只允许物理 0 和 1，对应 CUDA 逻辑 2 和 3。每次加载前检查空闲显存、活跃进程、利用率、型号和 UUID。下方示例用物理 0 进行开发，设备忙时停止。不要将逻辑卡号传入 `--physical`。CPU 任务保持单线程，向量写入串行执行。

```bash
set -euo pipefail
bash run.sh stream_base.py
bash run.sh ask.py
bash run.sh download.py air market weekly press
bash run.sh backfill.py air market
bash run.sh editions.py
bash run.sh build_bank.py --check
bash run.sh build_bank.py
bash run.sh act.py first dev --physical=0
bash run.sh embed.py initial dev --physical=0
bash run.sh replay.py
bash run.sh act.py rule dev --physical=0
for query in adapt follow counter cold; do
    bash run.sh act.py "$query" dev --physical=0
    bash run.sh embed.py "$query" dev --physical=0
done
bash run.sh act.py inspect dev --physical=0
bash run.sh evidence_gate.py
bash run.sh radar_fetch.py
for bank in changes radar; do
    bash run.sh observed.py "$bank"
    bash run.sh index_more.py "$bank" --physical=0
done
for scope in previous fresh; do
    bash run.sh skill_rank.py "$scope"
    bash run.sh one_read.py "$scope"
    bash run.sh robust_auto.py "$scope" extra
    bash run.sh robust_auto.py "$scope" cold
done
bash run.sh act.py branch dev --physical=0
bash run.sh embed.py branch dev --physical=0
bash run.sh passages.py --physical=0
bash run.sh experience.py
bash run.sh act.py lesson dev --physical=0
bash run.sh act.py refine dev --physical=0
bash run.sh embed.py refine dev --physical=0
bash run.sh freeze_panel.py dev
bash run.sh score_panel.py simulate
bash run.sh freeze_panel.py register
```

早期探索的复现入口还有 `calibrate.py opening`、`calibrate.py adapt`、`calibrate.py rewrite`、`novel.py`、`decision_test.py`、`counter_eval.py` 和 `analogue_check.py`。它们只使用早期拟合与校准数据，须在登记方案前运行，正式消融不依赖这些探索分数。

两张 3090 都空闲时可在不同终端分别执行下面的两条命令，或顺序执行。所有向量写入有互斥锁。同一阶段中断后在原物理卡继续，已生成的单条输出从缓存读取。

```bash
bash run_review.sh 0
bash run_review.sh 1
```

全部推理完成后，先冻结七项预测。首次评分只能对本次登记的 231 个内部时点执行。评分完成后只使用上面的只读核查命令。

```bash
bash run.sh freeze_panel.py freeze
bash run.sh score_panel.py assess
```

## 结果文件

| 文件 | 内容 |
|---|---|
| `base/calibration.csv` 和 `calibration/matched/baseline.csv` | 初始和重新校准后的固定背景预测器检验 |
| `assessment/metrics.csv`、`seeds.csv` | 逐任务及七项等权结果、训练种子与区间 |
| `assessment/paired.csv` | 组间差值、三种块长的配对区间、纠正、损害和精确检验 |
| `assessment/requests.csv` | 查询、主动停止、格式错误、未触发和缺失 |
| `assessment/audit.csv` | 实际读取、概率变化、原样回退、分类翻转和纠错 |
| `assessment/reads.csv`、`changes.csv`、`matched.csv` | 每条证据、不同文档、不同预测及逐样本配对 |
