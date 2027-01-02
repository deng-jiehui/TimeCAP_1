# 原训练期外部事件实验

## 问题和边界

在相同的常规信息和预测分布上，训练反馈能否让自主搜索比自动检索更准确？搜索、阅读、修改预测是三件事。自进化检索已有 [SEER](https://arxiv.org/abs/2610.04109)，按预测回报训练搜索已有 [Do Your Own Research](https://arxiv.org/abs/2610.01955)。本轮研究同一历史时点上，改变查询或放弃修正各自避免了多少损失。不主张首次用误差反馈改查询。

使用原七项训练期内全部 5,339 条时序记录，保留原始固定常规背景、摘要、样本时钟与滚动决策。按任务时间顺序分 60% 拟合、20% 校准、20% 历史复核。前段有 446 条用于建立历史或隔离时间边界，已有 2,755 条可配对的预测。校准 1,067 条。尾段 1,071 条的答案在本轮预测冻结前不读取。这一段曾用于其他研究，所有结果均为历史研究。原验证 881 条和原测试 1,782 条的标签不用于本轮。

## 训练和计分

- 搜前只有预测历史、固定常规结果、时间与提案。动作包括不搜。各策略在同一份截至当时的索引上最多执行一次查询，读同一长度上限的一段原文。离线探索多个反事实时会额外付费，分别统计提案、查找、阅读和实际修正量。
- 搜后才有命中、正文和证据判断。动作包括保留原预测。无返回、不搜及拒绝采用的分支须按位复现原概率和类别。外部公告限于当时可被查证的版本，在线检索只用于发现来源。发布机构适配器只转换字段、地域、时区和版本，不按任务手写决策。
- 同一个已结束的历史目标上的收益使用原预测与动作预测的实际多类 Brier 损失差，损失为平方距离的一半。不搜与保留的收益为零。反事实训练不得将两个都比原预测差的动作强行标为正例。提案的额外收益须扣除相同读者对自动检索的收益。另记录对宏 F1 决策的影响，不能用采纳率替代精度。
- 当前时点不可读取未来标签、提前知道当前查询命中或用近期新闻改写过去。跨任务学习按实际成熟时间隔离。固定预测器使用原三训练种子 2022、2024、2026。9B 阶段固定版本、种子 2026、温度 0、top_p 为 1、输出上限 48，共享相同提示的结果。生成次数不当作独立种子。
- 训练期允许反复探索。所有参数、融合与选择逻辑只用拟合和时间顺序校准证据，预先记录版本与校准选择。对同一轮末段先保存各组全量预测与摘要散列，核对后才一起评分一次。后续不得按末段结果反调。

## 必要对照和通过条件

固定常规背景、只改原决策的无搜索组、仅问题与问题加摘要两种自动查询、拥有同等拒绝权的强自动组、未训练自由查询、学习选题、强制搜索、禁止保留、遮蔽正文和打乱反馈均须同样本核对。遮蔽保留可用时间、发布机构、标题，屏蔽正文及其派生分数。用同一搜索词和索引测量遮蔽正文，另用相同阅读预算的对照检验检索本身。若搜索总量不同，还要报告限额对照。没有完全匹配的干预时明确不可分离的分量。

主要指标为七任务等权宏 F1，另报告逐任务 κ、平衡准确率、AUROC、Brier、三种子标准差、改对和改错数、精确 McNemar 检验。配对时间块自助抽样 20,000 次，同一时钟共同重采样。沿用主块长 8，检查 4 和 16。主要比较包括固定背景、校准期最强匹配自动组及遮蔽正文。报告多重校正后的区间。三种子同向、相对两项主要基线的校正区间下界都大于零且不同块长方向一致，才称本轮有稳定提点。若要归因于自主提问，还需排除单纯校准、少搜以及标题线索。任何历史结果都不能代替新样本或原论文测试结论。

## 搜索与保留的配对实验

每个时点先在相同的 9B 上提出开放问题和备选问题。原始候选和 STOP 使用完全相同的初始提示重新计算条件似然。训练只更新最后一个 MLP 下投影的秩 8 低秩参数，固定学习率 0.0002、批量 2、3 轮。下一批只加入新成熟的经验。另有同任务同可用性内打乱反馈和移除 STOP 的对照。正常、打乱及无 STOP 都训练三个种子。实际选择用更新前后的平均词元对数似然差。独立的重新写词实验把更新直接用于自回归生成。

- 纯正文实验将正文连同来源和标题的读数与单看来源和标题的读数作对数比，再把增量加入常规预测。将正文遮掉时两次读数相同，故该消融必然回退。另有可自由使用标题预测的组，检验这个机械回退的局限。
- 历史均值只能使用该策略在过去时点实际打开过的证据。历史均值替换组和上一时点替换组沿用主组采纳位置，只作机制拆解，不能视作完全没有看到本次证据的可部署算法。
- 训练新措辞的直接干预保留无效返回。固定可发出查询的时点做同预算对照。训练期用另外两条自动查询对同一文章读数做交叉检查。观察到候选内容相同的时点仍纳入分母。限制为一次查询不代表生成开销相同。

拟合和校准时依次运行以下命令。GPU 命令以本机物理 0 举例，需要先核验空闲、型号和 UUID。物理 1 对应逻辑 3，两种映射不可交叉。预测历史尾段时将下列校准命令的 cal 改为 review。尾段不自动评分。

```bash
bash run.sh test_value.py
bash run.sh test_utility.py
bash run.sh value_quality.py
bash run.sh value_examples.py
for split in fit cal ; do
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_capture.py "$split" --physical=0
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_read.py "$split" --physical=0
    bash run.sh value_panel.py "$split"
    bash run.sh value_check.py "$split"
done
bash run.sh value_lessons.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_adapter.py cal --physical=0
bash run.sh value_policy.py cal
bash run.sh value_actions.py cal
bash run.sh value_agent.py cal
mode=joint
CUDA_VISIBLE_DEVICES=2 bash run.sh value_generate.py cal "$mode" --physical=0
bash run.sh value_extend.py cal "$mode" register
CUDA_VISIBLE_DEVICES=2 bash run.sh value_extend.py cal "$mode" embed --physical=0
bash run.sh value_extend.py cal "$mode" search
CUDA_VISIBLE_DEVICES=2 bash run.sh value_extend.py cal "$mode" consume --physical=0
bash run.sh value_phrasing.py cal "$mode"
```

依赖已有的原训练期快照与本地模型。提案计数以 proposals/verified 的逐条提示和答案哈希为准。原始事件库保持不变。质量检查保存单独的历史周报补充版本，不回填旧分数。标题与正文完全无重叠词只是核查线索。搜索 API 只用于发现公开来源，不可直接把摘要或后来的搜索结果加入当时证据。

## 扩展正文与选题反馈

建立第二版索引时，旧文档和旧预测保留。公开预告只在已公布且所指时间段与目标相交时出现。原始公告、提取段落和阅读内容各有独立标识。未核实的版本和冲突记录排除。候选库有覆盖并不保证含有信息。拟合期另作词法探索，先观察每种实际出现的文体中最匹配的一段。只在当时已经结算的样本上学习残差词汇，按时间顺序分开初筛、方向核对、后期损益。反馈随机化组也保留原文章和同一背景。每个任务使用同一套算法。模型把历史经验写成待检验的线索，看到新预测后自行写搜索词。模板组只使用同一历史线索，不调用模型改写。

以下示例在已有发布版本和历史缓存上执行。在线收集需额外保存获取时间和内容摘要。新版本有独立的清单，已完成项目校验后跳过。候选列表的探索成本和部署时一个请求的成本分开报告。

```bash
bash run.sh test_evidence.py
bash run.sh value_matrix.py offline
bash run.sh value_matrix.py parse
bash run.sh value_calendar.py
bash run.sh value_books.py
bash run.sh value_offers.py fit
bash run.sh value_offers.py cal
bash run.sh value_topics.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dense.py add --physical=0
bash run.sh value_dense.py search --stage cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dense.py read --stage cal --physical=0
bash run.sh value_views.py cal
for mode in history randomize ; do
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_reflect.py cal "$mode" --physical=0
done
bash run.sh value_reflect.py cal register
CUDA_VISIBLE_DEVICES=2 bash run.sh value_extend.py cal experience embed --physical=0
for policy in joint experience ; do
    bash run.sh value_dense.py search --stage cal --policy "$policy"
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_dense.py read --stage cal --policy "$policy" --prior joint --physical=0
    bash run.sh value_views.py cal --policy "$policy"
done
```

## 计量字段与时间对照

当外部来源本身定期提供数值预报，固定读取它有可能复现全部增益。计量对照从相同标签词汇、已结算的历史里寻找重复出现的数字及单位。估计给定原预测时该数值的正常范围，用偏离量与历史误差的相关方向修正概率，任意两类之间的赔率调整幅度不超过三倍。过往收益不正时不搜，缺数时保留原预测。预报者、目标和单位的语义能否对上仍需检查。表格中重复的数字和日历词可能形成伪信号。

时间对照在同一段原文的上游公告里比较两种时间窗，分别取名义日历和固定背景实际签发后等长的一段。全部组的样本日期、公告发布时间、原预测、结算时间保持一致。只用已知的历史观测和项目保存的时钟恢复签发点。这是对齐敏感性分析。学习到的字段也可能改变，不能直接用两组之差量化生成式查询的贡献。

```bash
bash run.sh test_chronology.py
bash run.sh value_soft.py cal prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_soft.py cal train --physical=0
bash run.sh value_soft.py cal predict
bash run.sh value_schemas.py cal
bash run.sh value_clocks.py
bash run.sh value_timing.py fit
bash run.sh value_timing.py cal
bash run.sh value_timing.py cal --evaluate
bash run.sh value_experience.py cal standard
bash run.sh value_experience.py cal fresh
bash run.sh value_experience.py cal reflect
```

## 独立发布、执行和排序检查

同一发布机构在同一时刻发布的数值只给字段筛选提供一次训练支持。旧稿在多个时点重新出现不能增加样本量。回看历史时仍列出所有预测时点。四个时窗组合分别替换训练和阅读时间，比较字段变化是否会影响分数。额外的正文实验把直接估计类别和估计相对固定背景的增量分开，与独立标题及数值组对照。排序分析只比较当前时点之前的已打开材料，任何各时点相同的类别偏置都不能改变排序。该检查不能用未来分位数。

经验笔记里返回 STOP 时，执行器在调用检索前退出。为计算强制查询消融，离线仍会生成并阅读被跳过的候选。实际部署的查询数和这种实验开销不同。标题组和上一期组各自有明确的可见字段。查询格式按原解析器判断，另记长度、年份及命令词。

```bash
bash run.sh test_public_release.py
bash run.sh value_unique.py cal
bash run.sh value_witness.py cal
bash run.sh value_routine.py
bash run.sh value_rank.py
bash run.sh value_stop.py cal
```

## 搜索词是否真的查到了事先要查的证据

先用已结算的旧报告比较给定同一常规预测后，各类公告比自动查询多消除了多少误差。数字线索要跨独立期次检验。文字线索只作为提示。对当前得分最高的类别和有竞争力的另一类，检查哪个量的变化能影响这次判断。提示中只有历史得到的字段名和应注意的方向，没有当期读数。缺少可用线索时沿用未训练提问，另有无提示则不搜的对照。

同一问题有四种表达，分别是原问题、原问题附上所学的首条线索、原始自由提问和加入线索的自由提问。四组使用同一目录、同一个阅读器。另列固定背景、只校准、标题、强制更新、旧文替换等对照。校准组即使不搜也会调整原始概率，严格回退须与它自己的无搜索组比较。额外核对第一条线索指向的字段能否在返回的原文中找到。文体一致和词语重叠不能代替字段存在。独立的数字核验只在计划中首选数字的时点发出请求，未发出的位置仍纳入全量统计。即使命中，具体数字对预测的作用也要单独验证。

```bash
bash run.sh test_query.py
bash run.sh value_resid.py cal
bash run.sh value_correction.py
bash run.sh value_triggers.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_goal.py cal write --physical=0
bash run.sh value_goal.py cal register
CUDA_VISIBLE_DEVICES=2 bash run.sh value_extend.py cal facts embed --physical=0
bash run.sh value_dense.py search --stage cal --policy facts
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dense.py read --stage cal --policy facts --prior joint --physical=0
bash run.sh value_views.py cal --policy facts
bash run.sh value_facttrial.py cal
bash run.sh value_fulfillment.py cal
```

## 提问偏离、公告修订和常规信息复读

学习到的字段容易在改写时丢失。把事先提出的核验字段放在生成词之前，只提交一次查询。另测不带线索的生成、同一字段加初始生成、自动填入字段及打乱学习回报。区分“不同文档”和“新段落”，不同出版物也可能给出相同原文。字段原样出现、原文包含能读取的数值、数值真的改变预测是三步不同的检查。简单的更新方向正确也可能来自标题或对同一地区的长期偏置，须检验移除当前正文后的效果。

配对公告检查同一机构、同一地点、同一字段与同一有效时间。对当前时钟和提前 12 小时的时钟各取当时最近一份可用的预报，发布缓冲为 30 分钟。依据[发布说明](https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf)，多小时累计量用时段末端对齐，单时刻的量直接按印刷时钟对齐。列上没有提及某现象仅表示没有提及。无法严格配对时不计算修订。对原数据中其他发布序列，逐期变化只作敏感性分析。用已进入固定背景的数值训练第二个读者属于无新增信息控制。对照检查中即使出现高分也不能记为搜索收益。

[区域雷达档案](https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/)使用历史文件时间和地理参考，按一份原始扫描覆盖的多个地区复用，文件缺失、发布过晚或版本时钟不明确时不可作为可见证据。雷达反射率不等同于地面降雨。数据提供方在 2014 年 7 月修改了杂波清理流程，跨时期适用性需要单独核对。

```bash
bash run.sh test_announcements.py
bash run.sh value_protected.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_extend.py cal constraint embed --physical=0
bash run.sh value_dense.py search --stage cal --policy constraint
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dense.py read --stage cal --policy constraint --prior joint --physical=0
bash run.sh value_views.py cal --policy constraint
bash run.sh value_matched.py cal
bash run.sh value_matched.py cal --soft
bash run.sh value_clauses.py cal
bash run.sh value_sieve.py
bash run.sh value_clauses.py cal --policies standard facts constraint
bash run.sh value_sieve.py --policies standard facts constraint
bash run.sh value_vintages.py
bash run.sh value_updates.py
bash run.sh value_changes.py cal
bash run.sh value_changes.py cal --single
bash run.sh value_newscheck.py
bash run.sh value_again.py cal
bash run.sh value_mosaic.py --offline
bash run.sh value_mosaic.py --minutes 30
```

## 从上一时点起追踪新消息

同一查询在原索引和新增时间约束下各运行一次。后者只在当前可见的档案中，保留上一个不同预测时点（含）之后、此次截止时点（不含）之前可用的报道。正文一致的转载取索引内最早可用的一份。若原件已不在当期目录中，无法保证历史上从未出现过。所有策略共享索引、时钟、读者和字数上限。另存的相似度、报道量和来源分布是独立的诊断输入。遮蔽正文时不得沿用这些正文派生特征。固定常规读数重用、只看标题以及只利用旧版本都单列，不把加强原预测算作搜索贡献。

公开观测的下载地址与时钟记录在各自的适配器里。历史报价采用 [HistData 的固定美东标准时](https://www.histdata.com/f-a-q/)，等该分钟结束再加五分钟才允许使用。[Cboe 波动率日值](https://www.cboe.com/tradable_products/vix/vix_historical_data/)在记录日的零时 UTC 加 48 小时后才可见。两者是事后归档数据，无法排除历史修订。雷达使用 [IEM N0R](https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/) 的地理网格和反射率色表。文件存档修改时间若不能验证，整帧弃用。空白回波不当成无雨标签。两个时刻的图片只用于计算截至当时的位移和局部强度变化。

站点公告按同一个发布版本、同一套读数，分别提取原时钟日和标注目标日的字段。历史温度对齐可能造成二者相差一天。选择目标日前可见的版本时，仍以更早的截止时刻为准。任何目标区间以外的观测都不能充当答案。先存预测再评分，以下命令均不读取尾段标签。

```bash
for p in fit cal review; do
  bash run.sh value_last.py "$p"
  bash run.sh value_frontier.py "$p" index
done
bash run.sh value_promise.py
bash run.sh value_wire.py
bash run.sh value_marketwire.py
bash run.sh value_mosaic.py --minutes 150
bash run.sh value_raster.py
bash run.sh value_windowfeed.py releases
bash run.sh value_raster.py --paired
bash run.sh value_windowfeed.py transport
```

以下步骤用于补读新命中的提示。先生成本段所依赖的查询和原版阅读结果，再按实际空闲的卡，在每次加载前执行设备核验。示例使用物理卡 0，对应逻辑卡 2。若使用物理卡 1，对应的两个数字应分别改为 1 和 3。校准和尾段的额外复用清单须包含已完成的各原有组，读取时仍按提示哈希去重。

```bash
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_frontier.py fit consume --physical=0
bash run.sh value_frontier.py fit view
for p in cal review; do
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_frontier.py "$p" consume --prior catalogue/experience catalogue/joint catalogue/constraint catalogue/facts initial/joint --physical=0
  bash run.sh value_frontier.py "$p" view
done
```

## 联合搜索新闻和观测

在 4,893 个可预测时点生成查询。档案增加 20,872 个版本标识。这里按完整版本去重，同内容的转发在每个预测时点再按正文去重。小时预报来自 [NOAA 历史公告](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins)，[技术说明](https://www.weather.gov/media/mdl/pub/lamp_hrrr_ams_new_orleans_1_6_16_final.pdf)给出了通常的播发延迟。实验保守地加 90 分钟，这仍是估计到达时间。使用 16 时和 22 时 UTC 的公告，控制发布日期后取共同覆盖的前 18 个小时。24 小时对照只能和上一份完整日预报比较，两者目标日不同。原始报文始终保留在本地。6 小时降水概率按时段结束小时处理，逐小时降水概率仅对其标注时刻有效。

主检索对于整天预报要求与标注目标日重叠，只收全长覆盖的版本。小时公告缺少季节字段时保持缺失。报价额外留一分钟使发布严格早于截止。模型在既定的生成长度内自由编写英文检索词。机构、产品、站点和数值列由原始档案决定。对相同文本只有一个搜索工具和一个阅读器。每次调用最多返回一个 1,500 字符以内的段落。原有正文较长时按原文的连续段落搜索，结构化资料返回有记录出处的表格摘要。相关性检索可能命中无关资料，这仍计入总预算。

校准阶段探索新公报和只看历史的强对照。顺序如下。重复执行下载工具时只校验已有文件，年度档案在本地保留，不能上传。

```bash
bash run.sh value_airhour.py
bash run.sh value_bulletin.py
bash run.sh value_hourcard.py
bash run.sh value_before.py
bash run.sh value_publications.py build
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_publications.py embed --physical=0
for p in cal review; do bash run.sh value_freshtrial.py "$p"; done
for p in cal diagnose fit review; do
  bash run.sh value_receipts.py releases "$p"
  bash run.sh value_receipts.py transport "$p"
  for k in issue pulse release local; do bash run.sh value_horizon.py "$k" "$p"; done
done
for p in fit cal review; do
  bash run.sh value_pairsearch.py "$p" retrieve
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairsearch.py "$p" read --physical=0
  bash run.sh value_pairsearch.py "$p" collect
done
```

单源结果均为校准段的机制诊断。没有事前选定该源时，不能把表现最好的行解释为政策能取得的成绩。检索索引的数量、分布、相似度以及过去可用的相邻版本分别作为对照，正文遮蔽后也要一起遮掉由正文派生的量。

### 可核对的正文与数值

同一条请求只返回一个段落。先按发布时间、有效期、地区与正文指纹复核，再对实际返回的版本查表。逐个从正文分隔符取出数值，要求键名、顺序、缺测标记和精度完全一致。初版子串检查有前缀歧义，独立校验会拒绝短数字匹配长数字。仅在该校验通过后使用对应的数值实验。没有对应的正文时单独记录未发起、格式错误、没有命中、无法解析与有证据但保留原判。此前发布日期和历史预期必须单独成组。

```bash
bash run.sh value_dispatch.py
bash run.sh value_literal.py
for p in fit cal review; do bash run.sh value_incremental.py "$p"; done
bash run.sh value_opening.py
for p in cal review; do
  history=()
  for policy in joint experience facts constraint; do
    bash run.sh value_pairsearch.py "$p" retrieve --policy "$policy"
    bash ../event_replay7/ready_gpu.sh 0 2
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairsearch.py "$p" read --policy "$policy" --physical=0 --prior "${history[@]}"
    bash run.sh value_pairsearch.py "$p" collect --policy "$policy"
    history+=("$policy")
  done
done
bash run.sh value_opening.py --extended
```

以上仅比较训练期内部校准段上的机制，不以多组中的最高分计算正式区间。读取最后一段的函数只保存预测，不打开这一段的答案。

### 先查适用性，再学习查询和改判

`value_consequence.py` 以先前已结算的样本构造收益。只使用训练早段拟合的发布物读数，在训练后段学习搜索价值。每篇历史发布物只收一次奖励。同一预报上同时核对保留原判、历史可预期的修正和旧版数值。保留、不查询的收益均为零。查询价值随事前类别概率和决策边界变化；不把当前有没有文档、正文内容或命中质量提前告诉查询者。

`value_mechanisms.py` 让同一 9B 读取旧版的系列名与字段名，交换两次选项顺序核对相关性。历史收益、真实数值、当前候选和答案均不可见。再由 9B 自由写出可复用的搜索词。查询阶段只接收学习到的线索，可以改写、另选问题或停止。`value_after.py` 比较读后保留与按同一批历史案例估计修正幅度。准确命中指定系列的模拟只用于拆分查找和阅读误差，不能充当真实检索准确率。打乱奖励、取消相关性判断和旧版替换都是诊断项。时间段内仍可能存在选择偏差，数据反复用于开发。

```bash
bash run.sh value_weeklyclaims.py
bash run.sh value_consequence.py cal
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_mechanisms.py --physical=0
bash run.sh value_after.py
for p in cal review; do
  if [ "$p" = review ]; then bash run.sh value_consequence.py "$p"; fi
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_mission.py "$p" write --physical=0
  bash run.sh value_mission.py "$p" register
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_extend.py "$p" mission embed --physical=0
  bash run.sh value_pairsearch.py "$p" retrieve --policy mission
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairsearch.py "$p" read --policy mission --physical=0 --prior joint experience facts constraint
  bash run.sh value_pairsearch.py "$p" collect --policy mission
  bash run.sh value_delivery.py "$p"
done
```

`value_weeklyclaims.py` 独立核对美国疾控中心周报原句，保留版本和位置，分开记录肺炎与流感、另含新冠的口径和临床实验室单周阳性率。必须命中同一段中的完整句子才能取数。该适配器未加入以上已固定的查询对照。录入条数不代表可使用的预测目标数。

### 当期信息、历史偏移及读取顺序

`value_attribution.py` 在原搜索决定下比较今天的正文、历史均值、前次正文、只给标题和完全遮蔽。另有限定两期都实际获得材料时才启用的成对对照，未配对时仍保留样本。旧读数和均值只使用更早决策已请求过的材料。这组替换首先诊断滞后与读者偏移，不能保证两次原文针对同一有效期。

`value_challenge.py` 提供相同的已知历史、常规信息名称、事前概率和实际返回的一段正文，询问哪一种相对赔率应调整或保留。每个文本原序、反序各判断一次，消除输出位置偏好。两次输出共同构成一个模型的观测，不算独立重复。标题对照保留发布者、标题和可用时间。查询内容与当前收益不进入新阅读器的上下文。

```bash
for p in cal review; do bash run.sh value_attribution.py "$p"; done
for p in fit cal review; do
  for order in normal swap; do
    bash ../event_replay7/ready_gpu.sh 0 2
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_challenge.py "$p" "$order" --physical=0
  done
done
```

### 区域预报图

从 [WPC 历史定量降水预报](https://www.wpc.ncep.noaa.gov/archives/qpf/get_qpf_images.php) 读取原始版次。图内的签发时刻加三小时作为可用时间估计。服务器迁移时间不能证明当年可见，公共历史存档也不能逐条重建真实网络到达时刻。核对图上三条日期、星期、月份、版本、有效时段以及图例。使用 [Natural Earth 行政区轮廓](https://www.naturalearthdata.com/downloads/50m-cultural-vectors/50m-admin-1-states-provinces/) 拟合固定投影，留出目标所在区域核验。旧金山周围参考轮廓到图面第 90 百分位距离超过四像素，精细点位核验失败。反向核对图上实线到参考轮廓。统一只取 12、24 像素半径的区域覆盖比例。边界线与标注视为未知。图示预报不等于实况。存档、时钟和空间核验分开保存，后两者未通过不得作为事件。

```bash
for group in daily deferred comparison; do bash run.sh value_areal.py "$group"; done
bash run.sh value_mapfit.py
bash run.sh value_imprint.py
for group in daily deferred comparison; do bash run.sh value_footprint.py "$group"; done
```

### 版次核验与两种调整方向

经济公告从 [美国商务部公告目录](https://fraser.stlouisfed.org/title/united-states-department-commerce-news-6148?browse=2020s) 与 [BEA](https://www.bea.gov/) 原始版本核对。只在首个来源缺失或版本太晚时再查发布方。核对印刷日期、解禁时刻、时区、版本元数据。发布方直存版还要求期号、星期与服务器修改时刻。取所有适用时刻的最晚值并加一小时。超过两周或时间含糊就排除。公告中的下一次发布预约只是当时已公布的计划。原文和排除表留在本机，网页重托管可能影响覆盖率。

新索引保留原有资料并加入完整公告、区域定量降水预报、两次雷达扫描计算的位移。位移属于观测外推。缺任一所需字段时整条位移记录不进入索引。每个查询只返回一个段落，读入的定量信息必须能从同一段落恢复，禁止读隐藏的高精度值。索引和网络抓取不访问结果标签。

`value_objection.py` 只在搜索前确定的最有竞争力的两个类别之间移动概率，保持两者的概率总和，赔率倍数在 1/3 至 3 之间。对比正文判断、相对标题的增量、两次顺序一致、明确保留以及反向对照。未请求、空结果、无变化与第三类别保持原值。拟合与校准诊断使用同一指标，不能据校准筛选表宣称独立提升。

```bash
bash run.sh test_objection.py
bash run.sh value_economy.py
bash run.sh value_publisher.py
bash run.sh value_register.py build
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_register.py embed --physical=0
for phase in fit cal; do bash run.sh value_objection.py "$phase"; done
```

### 检索与可见证据

`value_broadsheet.py` 合并已有的搜索词，只有材料池或查询变化时重新查找。相同模型上下文、标题和正文判断按散列复用。同一条数据上离线尝试多种问法的开销与一次实际调用的开销分开。每个策略只看到自己一次命中的那一段。站点和日历的适用性在建立资料库时统一核验。

`value_extract.py` 不接触结果标签。从可见文字提取统计量，保留每个段落与原文的散列。航空报码中未出现某个现象只表示没有记录。流感周报要在返回段落中重读出同一数值、疾病定义和检测对象。周报其他页可以否决冲突数字，不能补回被遮蔽的上下文。下列命令中 read 不带物理卡时只统计缓存命中和待判断的数量。

```bash
bash run.sh value_extract.py
for phase in fit cal review; do
  bash run.sh value_broadsheet.py "$phase" retrieve
  bash run.sh value_broadsheet.py "$phase" read
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_broadsheet.py "$phase" read --physical=0
  bash run.sh value_complete.py "$phase"
done
```

### 同一问题下辨别具体决策

`value_twins.py` 使用更早已经结束的相似预测估计当前公告相对原有信息的差异。三种读法分别为直接水平、给定先验的回归残差、相似历史预测之间的差异。拟合按资料的公开字段组织，同一目标每一类资料的训练总权重最多为一。在拟合后段计算收益前，学习样本的最晚结束时间必须早于该段第一条预测时刻。没有见过的字段给出零增量。`value_editions.py` 的按题名查看最新一份可用资料只用作来源诊断，不代表 Agent 检索结果。

`value_relevance.py` 延用旧的主题相关性问题并补入新资料。`value_questionset.py` 进一步拆分决策。对于 K 类问题生成 K 个单类对其余类的对照，二分类的两组对照等价，保留一组。让 9B 判断过去见过的哪种测量能区分候选结果、并尝试写出搜索短语或放弃。问题描述只来自拟合前段已结束的记录。`value_contest.py` 比较仅题名、问题加题名、自动补全字段、两种自由措辞、自由措辞加题名。开放文本可访问同一索引的全部合规候选。每次只取一个真实返回段落。离线评估多组提案另记检索次数。

```bash
for phase in fit cal; do
  bash run.sh value_twins.py "$phase"
  bash run.sh value_editions.py "$phase"
done
for program in value_relevance value_questionset; do
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh "${program}.py" --physical=0
done
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_contest.py embed --physical=0
for phase in fit cal; do bash run.sh value_contest.py "$phase"; done
```

### 历史收益与当前改判

`value_complete.py` 在读取扩展前的结果后才切换目录，避免同名清单解析到扩展目录。`value_appear.py` 同时核验来源、时间、正文段落与测量字段。对于一个类别和其余类别之间的对照，用对应赔率的变化更新两组概率，保持其余类别间的相对概率。`value_gambit.py` 从已结束的同一目标时间序列学习两个独立决策。先按既有预测状态估计问题的历史收益，再按实际返回的单条证据及预测状态定价。允许零步、半步、整步。提问前看不到当前命中和当期内容。训练时另记前次材料的收益，前次材料替换仅作机制诊断，使用当次的采纳条件。隐藏正文时数值分支必然退回，需与保留标题的可预测对照分开。校准段上全候选选择的点估计 75.765%，同预算自动 75.730%，强化常规 75.812%。相对自动检索的配对时间块区间包含零。

```bash
for part in fit cal; do bash run.sh value_appear.py "$part"; done
bash run.sh value_gambit.py cal
bash run.sh value_diagnostic.py contest open open routine auto open_clock_auto open_clock_static open_to_automatic open_to_evidence open_to_attach open_to_ask open_all open_force open_previous open_paired shuffled_open open_hidden phrase
```

### 扩大可探索的主题

复用 `timecap_asof7_delta_k32_h64_c0.1_reg16_s2022-26/inputs` 中的 IEM ASOS 观测和 HistData 美元兑日元分钟档。严格先验时间截断。站点报告预留 30 分钟，最早使用当前和约三小时前都有可核验观测的站点。微量与零区分。外汇报价用固定 UTC−5 的记录分钟结束、额外五分钟及一分钟查询间隔。每个时点的所有方法看到相同检索池，收到一段不超过 1500 字符的观测或原文。未重跑旧检索池中的相同推理。新池中的检索分开计费。

`value_widen.py` 允许模型初判不相关的问题进入训练候选。将是否值得查询交给历史验证。它记录了每个决策时点的离线探索，不能把多条候选都作为在线输入。拟合主体中前段用于学习历史测量，后段 1,105 条用于估计问题价值。历史尾部只生成冻结预测，不从这里触发评分。

```bash
bash run.sh value_nearby.py build
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_nearby.py embed --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_supplement.py questions --physical=0
for phase in fit cal; do bash run.sh value_supplement.py "$phase"; done
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_widen.py embed --physical=0
for phase in fit cal; do
  bash run.sh value_widen.py search --stage "$phase"
  bash run.sh value_widen.py read --stage "$phase"
done
```

### 把外部证据与重复校准分开

同一训练目标、同一发布时间与同一权重下，同时拟合能看报告数值的预测器和只看原预测的预测器。后者仍知道被解析的报告种类和字段是否存在。它是条件校准对照，不能等同于真正的正文遮蔽。动作通过已结算案例的平均收益选择查询及保留，未取得可用报告时精确回退。历史查询的训练成本在检索记录中另计。概率映射只访问同一策略更早真正使用的修正，排除相同时钟。

日志里改对和改错默认相对未经二次处理的固定概率。比较重读常规背景时必须重新对齐两组，不能直接用该列相减。discount 的 matched/earlier 和 bridge 的 newer/older 两对探索项分别使用不同预测器，不能用于版本归因。逐来源同预测器的版本对照在 value_exchange.controls 中完成。

```bash
for phase in fit cal; do
    bash run.sh value_analogue.py "$phase"
    bash run.sh value_exchange.py "$phase"
done
bash run.sh value_discount.py cal
bash run.sh value_bridge.py cal
bash run.sh value_stability.py cal
bash run.sh test_discount.py
```

### 学习一次查询和追问的决策收益

训练期按照原滚动决策给保留、采用不同幅度的动作记分。以当前已结束标签替换对应时点的预测，计算决策的期望收益变化，加上当时的多类概率损失下降。另比较只用概率、只看判对、只看软决策。主程序先记录每一步的决策，禁止根据当前没查过的内容选择动作。二次提问只在第一次真正发出查询后可用。同一来源类型、同一原文、同一篇文章或数值输出一样的第二条不能算作新证据。不同来源仍可能共享上游信号。

- second 组汇总里的 search 是至少查过一次的时点数。真实总请求需要逐任务在 detail 中对 0sent 和 1sent 分别求和。novel 是通过重复检查的可读返回，verify 指两次读数相对各自遮挡数值后的修正内积大于零。它只表明方向一致。
- 首次回答会改变下一步决策。clock_robot 控制复用另一策略的追问时机，属于事后的同预算干预。另报机器人自行决策的表现。recent 和 former 仅在同一预报期可核查两份公报时生效，两份都用 blend 读数。

```bash
bash run.sh value_credit.py cal
bash run.sh value_second.py cal
bash run.sh test_feedback.py
```

### 历史错误与开放提问

在早期的 1,650 个时点复盘查询。只有在下一阶段前已结算的记录参与训练。每个样本的每种文体只在训练时发现一份未计入过的新文章。文章主体前 12,000 个字符仅用于提炼训练线索。两段时间中与常规概率残差同向关联的词会写入经验，还包括历史提问常误命中的类别。关联词可能来自偶然，必须留给后续时点检验。

生成设置延续 9B 确定性解码。分别给模型来源描述、加入过往漏报和误报的线索、加入查询误投信息。另给预测前两种答案，让它自己写支持或反驳的搜索词，允许跨话题及 STOP。初步主题生成、检索成本和训练中的反事实探索需与实际预测时的请求数分开。早期语料可能参与过问题构建，只能作为训练。

```bash
bash run.sh value_ground.py
bash run.sh value_syllabus.py
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_debate.py --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_textpool.py embed --physical=0
bash run.sh value_textpool.py search
```

### 包含非结构化新闻的阅读对照

同一问题的全部检索仍用原 0.6B 向量和词法打分。题目相同、时间和文库完全相同的旧检索可复用。仅打开排名第一的一段。外部查询只负责形成训练候选，不按当前隐藏的文章选择查询。每个时点重复出现的文章只在计数时去重，未搜、无命中和没有足够历史支持的时点都保留在评价中。

```bash
bash run.sh value_lens.py fit cal
bash run.sh value_shared.py fit cal
bash run.sh value_news.py cal press
bash run.sh value_news.py cal news
bash run.sh test_semantics.py
```

- press 对所有措辞复用同一发布者的归一化岭回归。每个已结算决策最多给同一发布者贡献一条训练事实。相同可见内容和时点的输出必须相同。news 给同一查询的历史单独拟合读者，因此混合了措辞和读者差异。两者分别存档，不能相互替代。
- 只读标题保留标题、发布者、时钟、距发布时间的间隔和原常规预测。索引仍按原文进行搜索，因而这项干预只隔离收到文章后的正文阅读价值。blind 组连选题与采纳策略一起重新估计。same_title 复用查询并重新决定是否采纳。blank 沿用正文决定的采纳量，是事后拆解。
- 以自动检索所有可用的题目、标题、常见词和历史共现词为强基线。它与自主提问具有相同的历史训练和不搜、保留权限。clock_auto 复用自主组实际发出搜索的时间，分别在全部决策上比较。生成器返回 STOP、未命中或无从估计的机会均不得从样本中删去。

### 重复性、预测提前量与原始目标

先把历史按决策时钟切成两段。到第二段开始时还未结算的结果被隔离。两段历史都能获益的同一修正量才可使用。提前量和预测窗口长度可用于寻找相似历史。没有可用动作则精确保留。对照包含不查时钟、只用一段、不搜、强制查和打乱反馈。recur 的 field 同一查找上的遮挡只表示看不到数值，并保留已命中的字段类别。只有 word 用实际发布者、时间和标题另训了标题读者。

另在原常规预测器的输入空间上拟合事件增量。监督信号沿用原有连续目标或二分类目标。所有数据只处理当前阶段开始前已结算的部分。对每一训练决策、每种公告类型，把所有独立段落的权重之和归为一，重复段落只留下最早一次。正文层以时序、摘要、固定背景和公告头部为已知量，提取其余特征可解释的位置与离散程度变化。对每一类的累积概率用相同的位置与正尺度变换，零值、未查和拒绝保持原概率。header 在相同已检索到的来源与发布时间支持上仅估计公告头部增量。原文向量仍用于检索，不能解释成标题索引。

```bash
bash run.sh value_repeatable.py diagnose
bash run.sh value_repeatable.py cal
bash run.sh value_diagnostic.py recur word_agent word_agent routine word_auto word_agent_time_auto word_single_agent word_agent_paired word_agent_previous word_blind_agent word_same_title_agent word_no_clock_agent word_agent_always word_agent_all word_shuffle_agent
bash run.sh value_spine.py fit cal
bash run.sh value_unite.py early fit cal
bash run.sh value_surprise.py fit cal
bash run.sh value_native.py cal
bash run.sh test_native.py
```

两个候选池的提问干预含义不同。由早期数字公告构建的主题对应标题、模板、字段、首次提问、另一个提问和标题拼接。新文本主题则依次为标题、常见词、历史残差词、直接提问、收到历史误差反馈和再收到检索失败反馈。跨池统一的 words 列不能单独用来声称某一种提示方式的贡献。

### 正文、标题与搜索前的条件预测

使用本地 TabICL 作为独立的非线性证据读者，仅在原先三个训练种子上生成。先用常规预测、宏 F1 滚动决策参数、预测提前量和窗口长度单独预检。保留边缘分布的置换检验不通过或拟合段缺类时，新增读者只作负对照。所有下游组保留同一常规预测、样本和预算。每个发行方按已结算时点选一条最新且未重复的正文，匹配的标题与正文模型使用完全相同的训练行。标题保留上述状态、同一发布者、标题、时钟和发布距今时间。完整读者再加段落和可复核的数值字段。标题索引干预需要另做检索，这里只控制阅读。每个唯一输入有独立校验和，重启只补缺口。

```bash
# 先查物理 0 号 RTX 3090 空闲情况，启动器映射到逻辑 2。物理 1 号对应逻辑 3。
bash run.sh value_precheck.py fit cal --physical=0
bash run.sh value_contexts.py fit cal
bash run.sh value_conditional.py fit cal --physical=0
bash run.sh value_wagers.py cal
bash run.sh test_commitment.py
```

wager 使用已结算前段估计每个问题收到各类回答的条件概率，再用不重叠的后段回放估计回答对真实决策的影响。在看到当前答案前，为每个答案 a、目标类别 y 写入 p(y | a) ∝ p(y) P(a | y)，在 0、1/2、1 三档中预先确定修正比例。无报告或未采纳时保持原预测。按模型自身的回答概率加权，分支预测的均值恰等于常规概率。这只排除了模型内的无条件偏移，仍可能估计错误。用验证集的实际收益判断，不把预计收益当成结果。

word 对应发布者共享的正文读者。field 只处理可匹配的结构化数值，header 仅表示移除数值，仍有命中字段类别。native 估计连续位置与尺度变化。三者的回答只编码相对原预测或遮挡阅读后上调最大的类别，不能充当原文事实。每一类都比较了同时间自动、只读标题或去数值、允许不搜、全部尝试、收到后保持、过往回答与打乱反馈。past 在前一个可用预测时钟借用当时所问问题的回答类别，paired 使用同一可比较集合中的当前回答，不保证两次询问的主题相同。

### 可以逐字段验证的提问

```bash
bash run.sh value_tabcase.py cal
bash run.sh value_consistency.py fit cal
bash run.sh value_bid.py cal
bash run.sh test_recurrence.py
```

nonlinear 在同一题库、预算和保留策略下比较非线性读者、只看状态和同题标题。预检未通过时下游输出为常规原预测。bid 的提问策略只在历史中寻找能同时解释两个已结算时间段误差的观测量。先按机构和正文去重，再去除原预测、预测提前量和窗口长度可解释的部分。每个发布者选择方向相同且较弱一段仍有较高相关性的字段。历史残差循环错位后重复相同的选择，以任务内最大强度的均方值收缩，另保留打乱反馈、未收缩、分来源和只考虑排序的对照。错位用作经验降噪，不能作为独立显著性证明。早期输入沿用当时可用的原始概率，后期用已冻结的常规再读概率。

新时点依据已结算查询日志估计哪种问法可能取得所需字段，再对历史可能答案计算滚动决策收益。实际只对一条返回的原文、一个已核对字段作有界修正。找不到预定证据、无支持、没发起检索时原样回退。masked 完全取消数值输入，等于不许改判。另行训练的标题模型是更严格的阅读基线。对照时必须报告是否找到不同的证据，复用同一公告及同一事实时无法证明自主提问更强。

### 可检索的时段和同一正文约束

补充 22,964 条从当时发布的资料还原的时间序列。站点预报和观测保留逐站信息，市场记录保留盘中时段，周报按实际公布时间保留相同统计口径，不填补未公布值。[LAMP 技术说明](https://vlab.noaa.gov/documents/6609493/7858387/LAMP_overview_paper_AMS2005_final.pdf)中的降水类型是条件字段。发生概率、是否预报降水、若有降水的类型分别保留。新资料与旧资料可能同源，不能把检索库条目数解释为独立事件数。

```bash
bash run.sh value_sequences.py
bash run.sh value_shelf.py
bash run.sh value_shelf.py --physical=0
bash run.sh value_tracks.py fit cal
for phase in fit cal; do
  bash run.sh value_seek.py "$phase" --physical=0
  bash run.sh value_seekindex.py embed "$phase" --physical=0
done
bash run.sh value_seekindex.py search fit cal
bash run.sh value_valid.py fit cal
bash run.sh value_nooffer.py cal
bash run.sh test_sequences.py
```

逐次单独启动嵌入，释放前一进程的显存后重新检查 RTX 3090。完整索引下相同提问每个时点只执行一次。搜索旧库与搜索扩展库是不同实验，增量命中时对所有组使用同一新索引。单次最多取一段 1,500 字符的正文，全部反事实记录单列训练检索成本。若原文没有可解析数值，保留命中记录且不允许数值读者推断未写出的数值。正文验证入口使用 value_valid.py。它在读取签名产物后逐元素检查未通过支持阈值的情况，零权重下精确保留原预测。无候选的决策由 value_nooffer.py 记录，按不搜索计，强制查询的对照也不得虚构候选。

timed 按各发布者、原预测提前量和同一时间段寻找在两段训练历史上都能解释误差的量，再通过原先没见到的拟合后段检索和反馈估计是否搜索、要问哪一题、取得报告后是否保留。训练更新的是检索和改判策略以及给 9B 的经验，9B 生成权重冻结。没有随机生成重复。new 是新主题上的 9B 措辞，script 是同一组话题的自动标题、发布者加标题、再加所需字段。agent 与 auto 另包含旧题目。每个时点的标题、正文、发布时钟和响应都签名。release 只保留具有可核验年龄的时间特征，不是完整标题对照。mean 用该字段的历史中位数代替读到的值，仍可使用测量是否可用。新旧主题仅凭标题和发布者匹配时，所选字段和时窗会发生变化，不能归因于单纯换词。

### 将检索反馈和读数规则分开

```bash
bash run.sh value_anchor.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_journal.py --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revision.py embed --physical=0
bash run.sh value_revision.py cal
bash run.sh value_apprentice.py cal
```

第一步保持与 timed 完全相同的检索时点和返回值，将读数规则固定为当初积累决策经验时所用的字段、时窗和方向。另设只固定采纳比例、用新字段、用旧版材料和强制接受的对照。第二步分别将真实预测收益、只含检索命中信息、打乱结算结果的反馈交给同一个模型。选题由历史已结算预测的误差与当前最接近的两个候选答案决定。新提问可改写原题，也可提出其他主题或终止。每个时点只读同一档案中的一份可用材料。回复相同则复用同一读数，无命中也计搜索。不同提问词是否改变材料、概率与类别要分别核对。

在重复使用的训练校准段，new_teach 与 new_no_result 同时查询 632 次，218 次措辞发生变化，正文和预测变化均为零。对比 new_agenda，自由换题时有 560 次读到不同段落，319 个时点有概率变化，3 个时点至少一个种子的类别有变化。以上完全相同的预测不能作为相互独立的证据。没有发现文字反馈本身改善了分类。apprentice 与 anchored 的出题信息量不同，不能把两次试验的总分差直接归给改写器。

### 证据能否迁移，能否在查阅前写清什么时候值得问

```bash
bash run.sh value_transfer.py fit cal
bash run.sh value_portable.py cal
bash run.sh value_dates.py
bash run.sh value_almanac.py
bash run.sh value_predicates.py early fit cal
bash run.sh value_findings.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_scrutiny.py cal judge --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_scrutiny.py cal query --physical=0
bash run.sh value_exceptions.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_words.py cal embed --physical=0
bash run.sh value_words.py cal search
```

迁移试验只允许答案定义相同且已经结算的任务共享统计。对每份实际返回的公告，从印刷值的历史秩中去掉常规概率、提前量与季节可解释的部分，同一来源有多个站点时每时点总权重为一。比较本任务、其他任务、全部、方向一致、打乱标签和只看可预测部分。在反复使用的 1,067 个训练校准时点，共享历史的自主检索宏 F1 为 74.3860%，低于固定背景的 75.8116%。不能用少数任务的排序改善代替总体分类改善。

日历来自[美国 2019 年排期](https://bidenwhitehouse.archives.gov/wp-content/uploads/2018/09/pfei_schedule_releasedates_2019.pdf)、[2020 年排期](https://trumpwhitehouse.archives.gov/wp-content/uploads/2019/09/pfei_schedule_release_dates_2020.pdf)、[2021 年排期](https://bidenwhitehouse.archives.gov/wp-content/uploads/2020/09/pfei_schedule_release_dates_2021.pdf)、[2022 年排期](https://bidenwhitehouse.archives.gov/wp-content/uploads/2021/09/pfei_schedule_release_dates_2022.pdf)和日本国立天文台的[原表与修订说明](https://eco.mtk.nao.ac.jp/koyomi/yoko/index.html)。原文和版本哈希留在本地。每年取美国八个统计系列的原定日期，统一在上一年 12 月 1 日之后可用。日本原表按印刷或修订日期再延迟 72 小时。使用预测窗口最后一个 UTC 日历日，正文只代表排期，无法证明届时实际发布。日经标签的休市日持平效应应当作为观测日历单列。它不能证明下一次真实交易的方向可预测。

第一段训练历史产生可验证的问题。支持数至少五次，数值问题用早期分位值及端点，短语必须在一个原文段内出现，日历以按时可见的表为准。每个问题预先承诺只允许一次检查。语义相同的命中依次按发布日期、稳定标识选择证据。命中前不用当天任何候选材料决定查什么。前后两段各扣除结算隔离期，评价同方向概率修正的对数分数，同时扣除背景可解释的偏差。用每类被尝试的问题数收缩。这里的分值不是显著性检验。9B 对每类靠前的 16 个不同主题交换选项顺序做机制审核。自动对照可用全部主题，另比较同预算、相同短名单、去日历、遮掉证据、使用前一期、强制搜索等版本。

结构化检查直接返回满足断言的第一份证据，未找到也计费。自由搜索只读档案按检索词排第一的材料，若无法核实预先承诺的证据则保留原预测。两种工具分开分析。比较符修复只接受与原定方向和数值完全匹配的表达式，原解析分支始终保留。9B 通过 13 个条件，实际只用了 3 个。结构化检查 29 次，8 次命中，宏 F1 为 75.5488%。在有候选的时点全部查询共 452 次，分类相同，排序和概率分数略差。自由改写和自动模板均只核实一条正文，分别为 75.7683% 与 75.8317%。这些结果无法证明自选题、改写或日历具有独立的预测优势。完整校准对照见 portable、exceptions、verbal 三个目录。时间顺序末段仍未计分。

### 检验同一提问能否在不同读数方式下帮助预测

```bash
bash run.sh value_inventory.py
bash run.sh value_relay.py cal learn
CUDA_VISIBLE_DEVICES=2 bash run.sh value_relay.py cal judge --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_relay.py cal write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_locate.py cal embed --physical=0
bash run.sh value_locate.py cal search
bash run.sh value_reroute.py cal
bash run.sh value_diagnostic.py relay agent agent routine auto agent_matched_exact agent_headline agent_subject agent_experienced agent_evolve agent_year agent_paired agent_past agent_mean agent_always agent_retain random local veto
bash run.sh value_practice.py cal
bash run.sh value_switch.py cal
bash run.sh value_isolate.py fit cal
bash run.sh value_diagnostic.py isolate agent agent routine agent_matched_exact lag1 lag4 lag8 reference missing numbers matched zero width
```

inventory 只作诊断，包含已经看过的训练校准结果。学习脚本不读取该表。早期材料用于拟合本任务、其他同定义任务、合并任务三个读数模型。两任务的类别含义不一致时禁止互借经验。较晚的已结算记录检验同一发行方和同类公告能否同时改善宏 F1 与概率误差。按所有可用模型中最小的平均概率收益定价。各提问共用同一批历史决策，读数模型之间并非独立统计重复。未通过时的报价为零，不必检索。此处的复现条件是探索性设计，不能解释为显著性检验。

9B 在不看当前原文和结算结果时评议来源与任务的关系，交换选项顺序。比较直接否决、按相关概率定优先级及纯统计自动查询。relay 在一个阶段内对来源排序一次，每个时点单独判断历史命中值有没有可能改变一个种子的分类。报告该判断的强制查询对照，因为新的数值可能超出历史范围。agent 使用有明确地址的查询，agent_subject 才是把选定对象交给 9B 自由写词，agent_headline 用同一对象的标题，agent_evolve 可另选主题。practice 在之前的时点回放问题，选择过去真正能找到相同材料的措辞。switch 在每个时点基于预先可见的概率和分类边界另行估值，允许换题，读完后选择不改、半量或全量。

对 1,067 个训练期校准时点重复探索，七项等权的三种子宏 F1 均值如下。

| 方案 | 宏 F1 (%) | 搜索次数 |
|---|---:|---:|
| 固定背景 | 75.8116 | 0 |
| 纯统计选择并查精确地址 | 76.5072 | 159 |
| 上一行改用与 Agent 相同的时点 | 76.5494 | 147 |
| 9B 参与排序，查精确地址 | 76.6662 | 147 |
| 同一选题按标题查询 | 76.6662 | 147 |
| 同一选题由 9B 生成词 | 76.6662 | 147 |
| 忽略可否改判，所有有资格时点都查 | 76.5862 | 600 |
| 动态换题，用历史概率误差控制采纳 | 76.6246 | 163 |
| 动态换题，混合分类和概率奖惩 | 75.6398 | 163 |

相对固定背景的差为 +0.855 个百分点，配对时间块区间为 [−0.035, +1.840]。相对 147 次自动检索只增加 0.117 个百分点，区间为 [−0.087, +0.340]。主要提升来自标普，自动方法也有这部分改善。固定背景和自动方法同样保留三种子。三个种子下方向一致仍不足以证明独立样本上的优势。按已知标题搜索与写词的比较没有增益。把历史分数写入提示后发生了一次预报时段错配，历史 230 份纽约公告均未命中，改回原问题后 230 份均命中。单纯少读正文导致总分上升不能归给改写。

isolate 在同一机构、同一查询、相同已付费记录、相同日期和相同常规概率下替换测量。先以缓存读数逐行验证两种计算完全一致至数值舍入精度。reference 以历史中秩代替当期观测，保留缺失掩码及预测条件；missing 连是否缺测也遮掉。lag1 在本次预测状态下使用上一期的观测，past 则连同上一期的预测状态一起替换。width 使用当前数值的幅度，因此不属于遮蔽。匹配前发现不可比较的行须限制在两端都可读的结果上，并继续报告全部样本。以上结果都不用于宣称已通过独立验证。

### 一次搜索后的复查

```bash
bash run.sh value_blocknull.py
bash run.sh value_semantic.py cal
bash run.sh value_confirmation.py cal learn
CUDA_VISIBLE_DEVICES=2 bash run.sh value_confirmation.py cal write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_verifyquery.py cal embed --physical=0
bash run.sh value_verifyquery.py cal lookup
bash run.sh value_follow.py cal
bash run.sh value_diagnostic.py follow language_lessons language_lessons first routine language_open language_subject semantic_exact semantic_headline blind_exact auto_fixes complete confirm pool reconsider
```

用语义向量和历史收益相乘，完全自动的排序可以复制 9B 的首次选题与全部预测。固定首次预测后，只在它改变至少一个种子分类时提出异议。用更早记录中的首次预测训练第二个问题，允许发现矛盾时撤回、改用独立读数、平均或扣除首份材料可解释的部分。每次只选其一。相同机构、同一材料或相同段落不算独立证据。第二次读到的材料按其真实来源执行历史规则，不能事后改用想查的来源。第一笔费用在 trials 下，第二笔见 second/records 下的逐条账与 totals.csv。若第二次失败，精确保留首次结果。

在 1,067 个训练校准时点上，首次搜索 147 次，其中 60 个时点改变分类，57 次有可用的历史复查方案。加入过往有效的选题提示后，合格回答由 2 次增至 56 次，14 个时点的概率发生变化，其中 9 次撤回首轮修正。结果为探索性。配对区间采用时间块长 8，正数表示有提示复查更高。

| 方案 | 总检索次数 | 七项宏 F1 (%) | 有提示复查与该项之差及 95% 区间（百分点） |
|---|---:|---:|---:|
| 固定常规背景 | 0 | 75.8116 | +0.936 [0.114, 1.833] |
| 首次搜索后停止 | 147 | 76.6662 | +0.081 [−0.134, 0.308] |
| 自动复查 | 204 | 76.7093 | +0.038 [−0.467, 0.486] |
| 9B 自由提问 | 204 | 76.6962 | +0.051 [−0.192, 0.290] |
| 9B 有选题提示 | 204 | 76.7475 | — |
| 自动复查只撤回 | 204 | 76.8248 | −0.077 [−0.202, 0.029] |
| 自动复查扣除重复量 | 204 | 76.9011 | −0.154 [−0.629, 0.294] |

首轮搜索采用同一来源的早期正文替换当期读数，固定本期背景和日期。按块长 8 生成 1,999 组替代值，15 组宏 F1 达到当期材料水平。这是已选方法的机制诊断。带提示复查对固定背景的三种子多数票改对 11 条、改错 16 条，宏 F1 受少数类影响。相对首轮的多数票改对 2 条、改错 3 条。只有同预算自动检索和同等使用证据的对照均能稳定拉开差距，才考虑将自主检索列为提点原因。

### 让提问者自己定义要核实的量

```bash
CUDA_VISIBLE_DEVICES=2 bash run.sh value_recipe.py --physical=0
bash run.sh value_bundles.py
bash run.sh value_critique.py examine
CUDA_VISIBLE_DEVICES=2 bash run.sh value_critique.py write --physical=0
bash run.sh value_repairs.py check
CUDA_VISIBLE_DEVICES=2 bash run.sh value_repairs.py write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_reconsider.py --physical=0
bash run.sh value_compendium.py
bash run.sh value_assimilate.py fit cal
bash run.sh value_tariff.py cal
bash run.sh value_recipe_trial.py cal
bash run.sh value_diagnostic.py recipe evolved evolved routine original response syntax updated auto auto_at_evolved original_at_evolved formula formula_at_evolved evolved_hide evolved_typical evolved_gate evolved_always evolved_permuted
```

从现有全量记录中重排 22,964 份按时可见的时序摘录，保留来源、原文及内容散列。4,846 个时点有可查证的数据。按[美国国家气象局 LAMP 说明](https://www.weather.gov/media/mdl/pub/LAMP_overview_paper_AMS2005_final.pdf)，降水发生与降水类型是不同变量。冻雨和雪两种条件类别互斥。相加后取补集，再乘当时降水概率可以表示该小时液态降水概率。不得把各小时简单相加当成全天至少一次下雨的概率。缺失条件类型时使用全部降水的对照只是代理量。超出 25 小时预报有效范围的材料不可用。输入时钟覆盖不到目标日时保留原预测。

9B 先提问，再根据训练前段已经结算的统计反馈、公式执行错误和公开的变量定义修订。只接受标量，禁止执行模型代码。模型有时仍把互斥变量当独立条件相乘。自动对照有相同的字段定义和明确的组合公式。所有比较按真实来源计费，一次查询只读取单个机构的单份记录。使用同一估计器分别评估对现有概率的条件修正、无条件方向或独立专家混合。每个公式的历史排名与支持度只依赖已结束的决策。训练段不足以辨认所有类别时不选任何规则。公式筛选结果不具备独立检验的含义。

| 训练校准时段，1,067 条 | 七项宏 F1 (%) | 查询次数 |
|---|---:|---:|
| 固定背景 | 75.8116 | 0 |
| 原始公式 | 75.1916 | 370 |
| 加入早期统计反馈 | 74.9100 | 436 |
| 再加入执行修复和字段定义反馈 | 74.9100 | 436 |
| 加入同定义任务的提问 | 73.9456 | 398 |
| 自动统计和组合公式 | 74.6765 | 659 |
| 自动统计和组合公式，匹配 398 个时点 | 74.7327 | 398 |
| 只用组合公式，匹配相同时点 | 75.9417 | 398 |

加入同定义任务问题相对固定背景 −1.866 个百分点，块长 8 的区间 [−3.319, −0.483]，多数票改对 12、改错 25。相对同预算自动规则 −0.787 [−2.049, 0.400]。选择单个高分公式会过拟合，日经任务的宏 F1 从 64.09% 降至 53.99%。禁止以本轮为自主搜索有效的证据。字典只统计此前有足够发行记录的渠道，原始输出保存在本地，不能把某个预处理器的解析状态当作实际执行通过。

### 时间稳定性、真实反馈和连续部署

```bash
bash run.sh value_robust.py cal
bash run.sh value_stress.py cal
bash run.sh value_timecredit.py cal
bash run.sh value_diagnostic.py chrono full_prior_vector full_prior_vector routine first full_prior_language full_language full_vector surplus_language surplus_vector robust_language robust_vector center_prior_vector positive_prior_vector shuffle_prior_vector
bash run.sh value_relearning.py cal observe
CUDA_VISIBLE_DEVICES=2 bash run.sh value_relearning.py cal judge --physical=0
bash run.sh value_revisedprice.py cal
bash run.sh value_diagnostic.py relearn experience experience routine automated prior shuffled experience_matched experience_subject experience_headline experience_evolve experience_ignore replicated_experience_soft replicated_shuffled_soft
bash run.sh value_restate.py cal
```

把较晚的拟合期按不同预测时刻分成连续三段。按类别分解对数评分的局部导数，考察增大或减小哪些类别的概率在每段都有用。124 个候选中，34 个的整条回答在三个时段的方向都为正，打乱同段标签后有 40 个，简单符号检查不够。这里包括单类别时段，只用于统计诊断。另在相同的查询和常规状态上替换正文，比较早期随机读数、中秩、上一份正文以及真实观测。早期单个机构的训练例数有限，随机读数来自同类公告，不保证同一机构。原先 6 个满足跨读数模型复现条件的提问，无一在每段的导数上都超过 16 组替代读数的均值且累计 Brier 有改善。

不按各组重新选阈值。三段方向稳定且跨读数模型复现的语义自动检索，查询 84 次，宏 F1 为 76.6171%，相对固定背景 +0.806 个百分点，95% 配对时间块区间 [−0.047, 1.771]。与首次查 147 次差 −0.049 [−0.271, 0.177]。节省查询可以观察，尚未证明等效。9B 直接否决同一批候选后 0 次查询。

用三种反馈重问 9B 要不要保留选题。交换选项，取两次对应选项概率的均值，超过一半才接受。未见反馈、真实反馈、同任务打乱反馈的宏 F1 分别为 75.8116%、75.9464%、76.0136%，查询 0、118、67 次。按 118 个时点原样自动检索为 76.7388%。真实反馈比同预算自动少 0.792 个百分点，配对区间 [−1.458, −0.162]。在纳斯达克对标普的例子上，同一提问交换 A、B 后 9B 两次都偏 A，校正后概率恰好 0.5。只作软加权时，三种反馈得到相同总分 76.6662%。应保留选项位置控制。

最后把存档概率输入相同的滚动决策器。新回放使用共同的较早 63 条固定背景概率热身，与原始存档的历史和温度可能不同。base 只替换当前时点，actions 再把过往判决写入，joint 还写入过往概率。三个版本都保证当期没有改概率时精确回退到新回放对应的固定背景。autonomous 放松这条限制，仅用于识别跨期影响。maximum 输出概率最大类别。单元测试核对了独立实现和截断未来后的一致性。

| 组别 | 原存档 | base | actions | joint |
|---|---:|---:|---:|---:|
| 固定常规背景 | 75.812 | 75.288 | 75.288 | 75.288 |
| 首次检索 | 76.666 | 75.226 | 75.302 | 75.666 |
| 9B 复查，有选题提示 | 76.748 | 75.331 | 75.414 | 75.634 |
| 自动复查只撤回 | 76.825 | 75.477 | 75.545 | 75.757 |
| 自动复查扣除重合部分 | 76.901 | 75.418 | 75.398 | 75.518 |

各列都是 1,067 条训练时点上的重复诊断，禁止把跨列差值归给某个单一机制。是否获得最新材料和能否从中形成校准良好的预测，需要分别报告。[WorldReasoner](https://arxiv.org/abs/2606.11816) 也研究了这一区别。[多模态何时有效](https://arxiv.org/abs/2506.21611) 讨论了外部信息相对于强时序模型的额外信号。仅凭重新标定预测不能证明自主检索有效。

### 缺口提问、发行记录与检索错配

```bash
CUDA_VISIBLE_DEVICES=2 bash run.sh value_discover.py cal --physical=0
bash run.sh value_treasury.py
bash run.sh value_bondlog.py retrospective
bash run.sh value_bondlog.py issued
bash run.sh value_announced.py
bash run.sh value_channels.py
bash run.sh value_skills.py fit cal
bash run.sh value_rehearse.py cal learn
CUDA_VISIBLE_DEVICES=2 bash run.sh value_rehearse.py cal write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_manual.py cal embed --physical=0
bash run.sh value_manual.py cal search
bash run.sh value_permit.py cal
bash run.sh value_diagnostic.py permit lesson lesson routine automatic automatic_matched target history open catalogue scrambled masked all_queries all_answers legacy_lesson
CUDA_VISIBLE_DEVICES=2 bash run.sh value_fitcheck.py cal --physical=0
bash run.sh value_guard.py cal
bash run.sh value_diagnostic.py guard check_lesson check_lesson routine lesson automatic automatic_match linked_yes linked_p linked_yes_match check_open check_catalogue check_scrambled no_keep masked
```

9B 根据问题、固定背景及较早的经验提出缺失证据，去重后 102 个提示。适配器由人实现，原始资料仅存在本地。用已有缓存复查时给 value_treasury.py 加 --offline。首次解析历史表需 xlrd 2.0.2。档案包含以下等级。

- [美国财政部拍卖登记](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/treasury-securities-auctions-data)指定的固定利率名义中长期债 310 场。[公告格式示例](https://www.treasurydirect.gov/instit/annceresult/press/preanre/2021/R_20211109_1.pdf)可核对证券编号和发行结果。286 份通过，21 份创建时间或修改信息未通过，3 份原文链接失效。按创建时间加一小时，实际网络到达时刻未知。
- [美国历史利率表](https://home.treasury.gov/interest-rates-data-csv-archive/) 1,004 条，[日本利率表](https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/) 976 条和[日本拍卖记录](https://www.mof.go.jp/english/policy/jgbs/auction/past_auction_results/index.html) 265 条单列事后汇编。日本利率按[下一个营业日当地 09 时 30 分发布](https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/qa.htm)再加半小时。另两项按日期零时 UTC 加 48 小时。无法排除历史修订。
- 从已有原文按[美国气象局行政区与事件分段](https://www.weather.gov/media/vtec/User%20Training%20-%20Hydro%20VTEC%20-%20slides%20and%20notes.pdf)核对 9,190 条初发及更新，保留 479 份正文。只陈述当地曾初次发布及原文覆盖的区间。城市中心所在县或相应预报分区须与该段一致，且公告晚于截止前 24 小时、早于截止、原文有效期覆盖部分预测窗口。全训练期 82 个时点满足这些条件。没有宣称预警在当时仍有效。

本轮是结构化记录的受控检索实验。每次最多开一条来源记录，可派生同一发行系列的历史差值。归档原文、数字和时钟共同保留。该目录比全篇检索窄，记录价格与 1,500 字片段方案不能直接换算。没有检索前查看当前命中或数值。历史相反和同向证据分别学习是否采用。新增来源对所有组可见，去掉新增来源也用相同反馈文本，只限制可查目录。9B 对四种提示给了 86 条不同请求，主动 STOP 为 0，放弃搜索由历史得分或核验规则执行。保留题目与摘要的自动对照。核验只用标题和原查询，三种位置轮换，自动组也可使用同一模型判断相关性。

| 1,067 条重复校准 | 宏 F1 (%) | 实际请求 |
|---|---:|---:|
| 固定背景 | 75.8116 | 0 |
| 历史收益与语义加权自动检索 | 75.4417 | 1,025 |
| 反馈查询，未核对是否答非所问 | 75.3954 | 708 |
| 未核对，剔除新增来源 | 75.3954 | 708 |
| 核对，目录提示 | 75.9103 | 429 |
| 核对，真实反馈 | 75.9103 | 429 |
| 核对，打乱反馈 | 75.8704 | 277 |
| 同时点自动检索 | 75.8413 | 429 |
| 同时点问题加摘要检索 | 75.9507 | 429 |
| 遮蔽证据 | 75.8116 | 429 |

核验消除了把美元兑日元当日经期货的错配。核验相对未核验 +0.515 个百分点，块长 8 的描述性区间 [0.082, 1.124]。相对固定背景 +0.099 [−0.108, 0.323]，相对同预算语义自动 +0.069 [−0.165, 0.329]。后两项的多数票改对和改错均为 0。真实反馈与目录提示得分一样。完全遮蔽读数时本方法强制精确回退，不能据此认定从正文提取了独立信息。新增来源和自主问句尚无可靠的净提升。本表未超过早先的强自动方案。实验仍只限训练期，原验证及原测试未重评。

## 同一时点隐藏读数并分别打开一条来源

```bash
bash run.sh value_exposures.py
bash run.sh value_probes.py fit cal
bash run.sh value_reveal.py fit
bash run.sh value_reveal.py cal
bash run.sh value_prospect.py cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_branchquery.py cal write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_branchquery.py cal embed --physical=0
bash run.sh value_branchquery.py cal audit
bash run.sh value_revelation.py cal
bash run.sh value_diagnostic.py revelation earlier earlier routine expected statistical exposure target history broad list random refute hidden signed raw count untrained
```

先用相同的极端随机树（128 棵，3 个训练种子）测量不同输入能否解释目标。1,067 条重复校准上的七项宏 F1 均值，常规输入 65.374%，另加当期发行资料 66.159%，包含事后整理的利率与拍卖序列时 66.212%。这是诊断所有信息的实验，读取成本不同，不能与单次搜索直接比较。

正式检索模型另拟合 192 棵树，排除事后整理表和额外常规字段。未知来源按较早训练样本的子节点质量积分，打开一个来源后只走该来源读数对应的分支，保持其他来源隐藏。用隐藏读数时的分支分歧、决策效用增量和较早窗口的预测损失、分类变化计算检索价值。该近似不保证是给定当前已知特征的真实条件分布。有效性预检未通过的额外预测器（日经、死亡率）保留原预测，仍计入总分。

9B 收到 102 个不同的提示，直接停止 0 次。历史反馈组在校准段发出 290 请求，289 有结果。宏 F1 为 76.0464%，相对固定背景 75.8116% 的差为 +0.235 个百分点，时间块 8 的 95% 配对区间 [−0.013, 0.540]，多数票改对 2、改错 1，精确 McNemar p=1。同预算自动、仅题目、打乱提示等产生相同的请求和逐例概率。没有观察到智能体提问的独立收益。所有结果只用于训练期开发诊断。

## 用相似历史作替换

```bash
bash run.sh value_analogs.py fit cal
bash run.sh value_analogcheck.py cal
bash run.sh value_interview.py cal
bash run.sh value_diagnostic.py interview joint_initial joint_initial routine joint_history joint_values joint_different nearest_initial probability_target probability_initial center_initial power_initial scale_initial any_initial any_target masked all
```

对每个来源独立训练同一规格的 128 棵树。按常规上下文与原预测的平方根概率匹配足量结算样本，取有效历史数的平方根向上取整。同一棵树、相同预测时点，把当期正文与这些历史正文分别代入，差异作为有界的对数概率增量。未命中、遮去报告、不搜都精确保留原概率。拟合段预检未通过的日经、死亡率全量保留原预测。五项共 77 个来源与任务组合。没有改变提问词、基础预测、索引参数和种子。

较早历史上满足概率损失和宏 F1 同向改善的组合只有 5 个，含跨领域的休斯敦降雨与标普九日隐含波动率。没有把这样的相关性当成机制证据。把 9B 初始提问按历史收益与语义相似度排序，1,067 条重复校准发出 381 次检索，宏 F1 为 75.7191%，相对固定背景 −0.092 个百分点，95% 配对区间 [−0.362, 0.185]，多数票改对 0、改错 4，精确 McNemar p=0.125。自动问题加摘要、单按历史收益排序、换一条 9B 问法同分。去掉收益排序只用问题为 76.1062%，直接用 9B 初始问题为 75.8271%。单个机构的历史得分对噪声敏感。以上为探索性比较。

## 相对时段、提问反馈和可执行的放弃

```bash
bash run.sh value_clockaudit.py
bash run.sh value_arrival.py
bash run.sh value_askwhen.py build
CUDA_VISIBLE_DEVICES=2 bash run.sh value_askwhen.py write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_precursor.py embed --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_precursor.py write --physical=0
bash run.sh value_precursor.py audit
bash run.sh value_anticipate.py fit cal
bash run.sh value_issueplan.py cal
bash run.sh value_diagnostic.py relative feedback_check feedback_check routine feedback_check_nominal feedback_check_open feedback_check_literal feedback_check_supplement feedback_check_keep bare_check catalogue_check random_check prior prior_windows_conditional history_matched target_matched masked
CUDA_VISIBLE_DEVICES=2 bash run.sh value_warrant.py embed --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_warrant.py write --physical=0
bash run.sh value_warrant.py audit
bash run.sh value_authorize.py cal
bash run.sh value_diagnostic.py warrant feedback_check feedback_check routine target target_matched history history_matched bare_check catalogue_check random_check ignore feedback_check_windows_nominal feedback_check_shared feedback_check_literal_from_now feedback_check_keep masked
bash run.sh value_intent.py fit cal
```

原训练期最早 60% 的天气历史存在两种时钟。对截止与标注日相差一天的旧记录，用已经过去的机场逐时雨码核查标签的对应时段。每个站点只在各候选时段至少覆盖 20 小时的相同日期上计算相关系数。按三个站点等权汇总，纽约在标注日与截止后一天内分别为 0.180 和 0.469，旧金山 0.059 和 0.243，休斯敦 0.203 和 0.428。雨码只用于已经结束的训练日诊断，预测程序不导入这份核查。没有改变原时钟、分类目标或原文有效期。扩展库记录较早一天的预报，作为相邻时段信息。已有 [LAMP 原文档案](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins) 补足 786 个缺口中的 780 个，增加 2,593 份带出处的时段记录。多个目标可引用同一份记录，不能按目标数当成独立发行次数。

9B 先从常规信息和历史误差提出自由词，后看命中的历史文档结构，给出数值表达式或 STOP。每个类别考虑验证和反驳两种意图，四种反馈共 128 条请求。真实反馈和打乱误差都只用已结算的前段。首次 116 条可检索，12 条含有目录分隔符。旧规则只在表达式组执行 STOP。默认的分段均值读者仍然可能改判。旧版 115 次请求全在日经，错把美元兑日元结果用于查询日经报价，宏 F1 75.2121%，相对固定背景 −0.599 个百分点，改对 0、改错 6。

新版本只把单个原样目录分隔符当作空白，支持一次标量和常数比较。沿用原生成，补未产生的指令，并给自动检索配同模型的拒绝权。分隔符修正后 32 条真实反馈提案有 16 条可执行、16 条主动停止。实际每时点只取领先类别的一条提案，用可改变决策的概率范围过滤，正文最多 1,500 字符。强制读取对照只放开拒绝，保留上述概率过滤。同一时点的自动对照在被分配的时点也付费，仍可放弃采用。

| 1,067 条重复校准 | 等权宏 F1 (%) | 正文请求 |
|---|---:|---:|
| 固定背景 | 75.8116 | 0 |
| 只用预测问题检索 | 74.4210 | 453 |
| 问题加摘要自动检索 | 74.8432 | 452 |
| 同时点问题加摘要 | 75.7558 | 322 |
| 自由提问，不给历史或目录 | 74.9483 | 332 |
| 只给目录 | 75.2287 | 332 |
| 打乱反馈 | 75.3125 | 338 |
| 真实反馈，按标注日 | 75.1113 | 322 |
| 真实反馈，忽略放弃 | 74.8929 | 575 |
| 真实反馈，按相对时段 | 75.4482 | 322 |

真实反馈相对标注日 +0.337 [−0.185, 0.985]，相对忽略放弃 +0.555 [−0.226, 1.371]。相对固定背景 −0.363 [−1.065, 0.420]，改对 12、改错 21，精确 McNemar p=0.1628。相对同时点问题加摘要 −0.308 [−0.819, 0.210]。区间按配对时间块 8 计算，仅用于重复校准。不同版本的全文来源、固定背景和时间截止相同，开销须另报缓存、提案、编译以及正文次数。最后一条命令提取已保存的 9B 提问末词和候选答案状态，未重做推理。

## 同一文档的逐条分差和按提问状态学习

```bash
bash run.sh value_directory.py fit cal
bash run.sh value_kinship.py cal
bash run.sh value_dividend.py cal
bash run.sh value_bidder.py cal
bash run.sh value_diagnostic.py bidder agent agent routine uniform_fixed uniform_matched decision_bids summary_bids summary_matched latent_fixed agent_bids placebo_bids subject experienced headline learnt_signed learnt_shrink always masked
```

原有历史试读表并未完全覆盖按地址查阅的结果，同一个时刻可能出现多份文档。对每个预测时点，统一按发布时间从晚到早、文档及片段编号从小到大选一份。对照原训练后段日志，找到 204 个额外命中，145 个早期对照的片段不同。复用能对应的读数，只补 227 个缺失的文档与时点组合。整张表共有 1,105 个时点、124 个任务与来源组合、21,069 个时点与文档组合。计算整张表只用于训练和离线核查反事实，单个部署策略只允许查一条。

对一个类别，原预测的 F1 记为 f，真实该类个数加新预测为该类个数记为 d。某例对该类分差的贡献等于预测指示变量之差乘以（两倍真实指示减 f），除以 d。分母为零按零计分。按类别等权、样本求和，精确复原全体宏 F1 差。对概率的线性插值另记录半 Brier 收益的一次和二次项。按提问前的 9B 状态与已生成问句的内部表示，从更早已结束的时点估计每次查阅的价值。邻居熵固定为训练样本数对数的一半，再与等权经验平均。局部估计是选择信号，不能解释成新策略真实分差。

在 1,067 条重复校准上，9B 状态加初始问句排序查 126 次，宏 F1 为 75.9737%。相对不查的 75.8116% 是 +0.162 个百分点，区间 [−0.906, 1.380]，改对 10、改错 8。相对同一批时点的历史等权自动对照 76.5283% 是 −0.555 [−1.405, 0.192]。自动自行决定时点查 147 次达 76.6662%。把选中的主题交给 9B 自由撰写问句与按标题查阅的分差为零。后两个对照记录分配次数，空结果、未按意图命中和原样回退都留在分母。这一轮训练更新的是动作收益记忆，未更新 9B 权重。配对区间按时间块 8 计算。没有证据据此宣称自主提问提高了精度。

## 先定义核验条件，再反查事前线索

[特权时间序列信息](https://arxiv.org/abs/2110.14993)讨论过只在训练时能看见的中间观测。[WorldReasoner](https://arxiv.org/abs/2606.11816)使用事后信息训练预测推理。本轮需要验证的差别在于让智能体自己提出可执行的事后核验条件，再从已有误差中反向学习值得在事前查什么，以及何时放弃。不能仅因有事后核验就主张原创性。

```bash
bash run.sh value_surface.py
bash run.sh value_teacherlog.py
bash run.sh value_hypotheses.py build
CUDA_VISIBLE_DEVICES=2 bash run.sh value_hypotheses.py write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revise.py repair --physical=0
bash run.sh value_revise.py verify
CUDA_VISIBLE_DEVICES=2 bash run.sh value_backseek.py write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_backseek.py embed --physical=0
bash run.sh value_backseek.py search
```

在每个已结束的预测期，用同时满足原目标结束和核验记录可用两个条件的观测训练。取决策后一个预测周期，含义和前文相对时间一致。当前的检索只能看决策前已发布的材料。以[爱荷华州立大学气象站存档](https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS)补 KNYC 的 905 天、21,653 条整点附近的报告。气象发布延迟是保守假定，回溯存档可能被事后质控，市场报价为代理行情，卫生公告用实际公布的版本。核验缺失不填晴天、价格不变或无病例。它们都不能替代原任务标签。公开材料的地址和内容哈希保存在本地。

智能体先为每个答案写直接核验与例外核验，用受限表达式执行。早期真实反馈、无反馈、打乱反馈共 96 项，64 项可用，25 项格式或字段有误，2 项变化或支撑不足，5 项主动停止。只对失败表达式给一次同源字段纠错机会，去重后 14 个新提示。纠错后 89 项可用，7 项停止。查找前驱材料时区分记录真实关联、打乱关联、只给目录和完全开放等提示。关联是已结束历史内的探索信号。生成及索引复用原确定性模型。训练期核验文档属于额外训练成本，推理期独立计费。

```bash
bash run.sh value_bottleneck.py fit cal
bash run.sh value_appraise.py cal
bash run.sh value_backcast.py cal
bash run.sh value_diagnostic.py backcast agent agent routine statistical history target plain shuffle semantic open factual settled_proper statistical_proper keep pay force mask wide event witness forecast linear direct_matched noise_matched semantic_matched statistical_matched
```

用已结束样本的经验分位与常规概率、季节、时距估计每个观测的意外分量。先从早期已发布材料拟合意外分量，再估计它对常规预测赔率的修正，岭惩罚为 8，两类之间对数赔率之差最多改动 2。后段拟合核对三个条件，包括意外分量的均方误差是否下降、总 Brier 损失是否下降、宏 F1 是否提高。只在有可能改变决策时发起查询，返回方向在历史上无正收益则保留原预测。这里的收益估计对整段动作计分，实际按可达性和方向过滤后收益可能不同。原始查询与实际命中均保存，近似匹配仍可能答非所问。例子包括用美元兑日元代替日经、标普的四个查询选择流感周报。未销毁这些错误或更换已发出的请求。

在重复使用的 1,067 条校准样本上，智能体查 182 次，宏 F1 为 75.2571%，相对固定常规 75.8116% 为 −0.555 个百分点，配对时间块 8 区间 [−1.257, 0.011]，多数票改对 3、改错 6。统计自动为 75.7164%，相对它 −0.459 [−1.122, 0.077]。按相同请求绕过核验直接从材料学习为 74.4608%，完整方法相对它 +0.796 [0.015, 1.669]。这一局部比较属于重复校准发现，不能推出自主搜索有价值。禁止保留组和完整组相同，遮蔽正文组强制恢复固定背景。拿掉反馈的版本没有请求。单独去掉验证条件会改变请求量，不等价于控制查询的消融。

## 成对假设检索与真实报道

```bash
bash run.sh value_casebook.py
bash run.sh value_foilindex.py
bash run.sh value_foils.py build
CUDA_VISIBLE_DEVICES=2 bash run.sh value_foils.py write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_foils.py embed --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_foilcontrol.py --physical=0
bash run.sh value_foilscan.py early fit cal
bash run.sh value_foilread.py fit cal
bash run.sh value_foilworth.py cal
bash run.sh value_foilpolicy.py cal
bash run.sh value_diagnostic.py foils agent agent routine auto bare reversed definition dictionary literal statistical mandatory commit both hidden agent_proper auto_proper agent_choose auto_choose bare_same literal_same target_same history_same dual_same headline_same statistical_same
```

原始气象任务按当日逐小时描述中出现 rain 且不等于 light rain 的次数是否大于零计分。先复核原拟合三地各 677 个标签。较早的 1,050 个可配对样本里，有 232 天出现小雨而没有达到正例条件。这里的规则只用于核对历史标签和给出一致的任务定义。所有方法使用相同的检索与决策过程。

[HyDE](https://arxiv.org/abs/2212.10496)已提出用假设文档作向量检索。这里让 9B 分别写支持和反驳一个答案的事前措辞，用两者向量和的方向作一次检索，再用返回原文与两者的相似度差作证据。假设文字没有发布时间，绝不能充当证据。每次最多打开一个真实片段，计入全文标题，正文上限 1,500 字符。全索引的 46,430 篇档案、210,306 段原文直接复用早前的向量。所有检索按半天为单位扣除 0.02 乘以一加年龄的自然对数。自动组有答案文字、历史关键词、完整定义和带关键词的完整定义，另有原问题、摘要检索等基准。对照词对和 9B 都能使用同一目标定义。最大值等双向查找单独记录为两次相似度计算，合并后只读一段。

反馈来自更早两个时段同向的词组和背景误差。训练需要回放不同词对的历史机会，推理只用历史收益选一个选题。调度只在常规决策有可能被有界证据改变且拟合后段分类、概率都改善时才查询。支持原判与挑战原判的实际净收益决定是否采用。早期 204 次新生成，134 次给出文字，70 次选择停止。带反馈的 31 组只有 18 组给出两侧，另外 13 组保留放弃。与初始语料主题一致不代表命中文档与问题相关，时间、来源、片段编号和完整词对都可查。

| 重复校准的全部 1,067 条 | 等权宏 F1 % | 请求数 |
|---|---:|---:|
| 固定常规 | 75.8116 | 0 |
| 双侧词对与历史反馈 | 75.8352 | 158 |
| 拿掉搜索前收益门槛 | 75.9146 | 450 |
| 不检查证据方向的历史收益 | 75.8940 | 158 |
| 同时去掉两项 | 75.9813 | 450 |
| 仅目录提示 | 75.7691 | 320 |
| 自动组按先前收益选题 | 75.2344 | 563 |
| 遮蔽两侧相似度 | 75.8116 | 158 |

相对常规 +0.024 个百分点 [−0.152, 0.204]，多数票改对 2、改错 1。相对本轮自动组合 +0.601 [0.061, 1.177]。相同请求时点，换成任务和答案文字并使用该词对自身的历史读数，智能体反而低 0.055 [−0.469, 0.276]。这一比较同时改变了阅读参数。以上为块长 8 的描述性校准区间，不能据此声称超过历史较强自动方法。丢失改动机会、搜索后拒绝和缺失报告分开计算。已有片段替换实验须保留词对编码、校准和采纳规则后才能进一步归因。

### 保持阅读器和训练历史不变的正文替换

```bash
bash run.sh value_foilsub.py cal
bash run.sh value_diagnostic.py foilsub agent agent routine find_definition find_dictionary find_statistical find_literal find_history find_target find_dual find_title find_previous find_bare find_reversed read_definition read_literal read_dictionary read_statistical read_bare
```

同一批 158 次请求上，用原来的提问词对、分数刻度、历史系数和方向门重新读替换文档，程序先与已保存的预测逐项核对。自主找到的文章相对统计排序为 −0.076 个百分点 [−0.347, 0.172]，多数票改对 4、改错 4。相对同篇仅取标题为 +0.316 [0.065, 0.574]，相对最近一次已读文章为 −0.186 [−0.450, 0.062]。这些是校准分析。利用正文的收益不能直接归给自主检索。

## 由缺口提问扩展可审计的公开资料

```bash
bash run.sh value_cfe.py
bash run.sh value_convective.py
bash run.sh value_outlookmap.py
bash run.sh value_fieldwork.py electric exchange outlook
bash run.sh value_cardsheet.py
```

已记录的选题中有休斯敦雷暴展望和美股波动率期限结构。按这两条需求补建通用数据接口，整理和核对过程有人参与，所有方法共享同一份存档。网络下载按来源分块，校验后可加 `--offline` 验证。几何解析依赖 requirements 中的 pyshp、shapely。三类内容保留原发布时间、保守可用时间、实际访问地址、内容摘要值和目标对应关系。仅使用早于决策的资料。

- [IEM 雷暴展望](https://mesonet.agron.iastate.edu/request/gis/outlooks.phtml) 按原始发布时间加一小时，按第 1、2 天选有效时段重叠的最近一个版本，缺范围或无一般雷暴图层时不推断零风险。保留市中心及周围九点的覆盖程度，原坐标为 NAD83，按经纬度直接投点，边界附近有位置近似。共 5,740 份时段和地点记录，对应 2,965 个决策。
- 同一条逐时预报的电活动行补 10,290 份。[早期和后期字段](https://www.weather.gov/media/mdl/lampheaders_201403.pdf) 分开保留，缺项与零值分开，双小时量仅在整个有效区间落入窗口时读取。这些行与同一期的原预报共享一份发行记录。
- [Cboe 月度波动率期货](https://www.cboe.com/markets/us/futures/market-statistics/historical-data/futures/) 的 42 个合约有 7,901 条非到期日记录。假设纽约当地交易次日 09:30 才可用，选择 5 天内到期月份连续的前六个未到期合约，保留每份曲线的 6 个来源。历史文件可能有事后订正。不能据此认定其为逐刻保存的实时版本。831 张日期与期限组合不同的表，部分时点多个任务共用。计算开销应分别列出读表和底层记录次数。

混合目录只要求最早一段有至少 24 天可用，数据接口按材料的时间轴和单位组织。保留每次查阅的来源 ID、附加字段的来源 ID、覆盖掩码和可用时刻。正文的表格转录只包含预测时点能获得的量，没有任何结果列。发布时间延迟为保守约定，非实测延迟。数据及正文在本地缓存，仓库仅存程序与复现说明。

## 在原预测相近、结果相反的历史上追问反例

```bash
bash run.sh value_waves.py fit cal
bash run.sh value_wavegain.py fit cal
bash run.sh value_spectra.py fit cal
bash run.sh value_crossquestion.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossquestion.py ask --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossquestion.py measure --physical=0
CUDA_VISIBLE_DEVICES=3 bash run.sh value_crossindex.py embed --physical=1
bash run.sh value_crossindex.py search
bash run.sh value_hearing.py fit cal
bash run.sh value_proceeds.py cal
bash run.sh value_counterbrief.py cal prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_counterbrief.py cal write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_counterbrief.py cal embed --physical=0
bash run.sh value_counterbrief.py cal search
bash run.sh value_crossbid.py cal
bash run.sh value_diagnostic.py crossbid agent agent routine statistical statistical_matched target history target_matched history_matched matched permuted receipt independent catalogue joint daily mask prior pay force keep
```

复用小时和按天的历史标签，逐报告分别学习日事件与分时成分的概率。每种读法使用三次训练各 96 棵极端随机树。分时成分只用于已经发布且维度相符的序列，其余使用整份报告。用于打分的分时外部概率先平均三个模型再与三份常规预测分别结合，外部模型的三个成员不当作三份独立的测试数据。另一路用报告内位置、峰值、变化和离散度等统计量，按此前可见样本的秩做变换，先剔除常规预测与季节能解释的成分，再学习有界的对数赔率变化。各比较只用截止前已发行的数据。

9B 在最早一段看 22 个有序的类别对。以原先两类的相对赔率为匹配条件，概括每种历史观测在两种结果之间的区别。首次 88 条检索词，真实和置乱对照命中相同发布者及标题的有 20/22。另有 116 项单调读数提案，66 项通过语法及标量检查，44 项放弃，5 项格式错误，1 项返回向量。通过语法也可能因为在过去无变化、缺值或方向相反而无效。对每个来源分别比较直接读数、语义读数和对照项的真实得失。主组固定用去除可预测成分的全报告读数。日经和死亡率在后段拟合的基础分类预检未过，仅保留作负对照。

再次查询时，9B 看到之前提问、实际命中身份和各项读数收益，可以更换选题、改词或放弃。共 14 个有资格的类别对，四组共 56 个请求，54 条独立提示，真实收益改变了 3 个首选结果。真实收益和错配收益仍有 13/14 个首选相同。美股六个改写都要求 SPXUSD，却匹配了 UDXUSD，两者不是同一个标的。命中错误被保留在结果里，本轮这一个来源未达到发出查询的条件。不能把标题相似理解为已经找到所需证据。

| 1,067 条训练期校准样本 | 宏 F1 (%) | 查询数 |
| --- | ---: | ---: |
| 固定常规或遮蔽所有测量值 | 75.8116 | 0 或 158 |
| 统计自动 | 75.6312 | 448 |
| 同时点统计自动 | 75.1541 | 158 |
| 同时点问题加摘要 | 75.6335 | 158 |
| 改写前 | 75.3969 | 270 |
| 改写后 | 75.4181 | 158 |
| 打乱收益 | 75.4181 | 158 |
| 忽略搜索收益门槛 | 75.6371 | 450 |
| 同时忽略搜索和保留门槛 | 75.3430 | 450 |

158 次请求中纽约 67、休斯敦 91，各缺失一次。实际 156 次都采用读数，去掉保留权没有改变输出。真实收益和打乱收益组的请求、概率和类别逐项相同。改写后相对常规 −0.393 个百分点 [−0.884, 0.074]，改对 9、改错 14，精确 McNemar p=0.405。相对同时点问题加摘要 −0.215 [−0.615, 0.188]，相对同时点统计自动 +0.264 [−0.394, 0.915]。全为块长 8 的描述性校准区间。不能证明检索词收益，不能据此打开历史尾段。

## 从真实预测错误生成全文检索词

```bash
bash run.sh value_filings.py
bash run.sh value_board.py
bash run.sh value_dispatches.py
bash run.sh value_leads.py
bash run.sh value_literals.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_literals.py write --physical=0
bash run.sh value_literalindex.py
bash run.sh value_literalread.py fit cal
bash run.sh value_literalgain.py cal
bash run.sh value_literalpolicy.py cal
bash run.sh value_diagnostic.py literal agent agent routine forced always open statistical random automatic
```

联网存档可分别追加 `--offline` 校验。先核对物理 0 号 3090 空闲，调用前按本机逻辑 2 映射。常规库的全文索引覆盖 4,893 个有预测的时点，44,957 份材料，207,721 个片段。每个时点只在已经发布、未过期且在距前一决策的间隔内（至少一天）的材料上查找。按本时点匹配的不同短语数排序，再按新鲜度打破平局。不用未来词频。区域和航空预报仅展示适用时段，讨论、新闻等正文内可能提到其他地区和时段。按段截取，不把跨段拼接当作一个词组。

9B 围绕原预测和最接近的备选类别，从例外、直接证据和突发改变三个角度提出查询。可以停搜，每次至多六个同义短语。比较无反馈、真实早期错误、错配反馈及出现频率。控制组直接用历史误差词、分段同向词、普通高频词或题面。每个查询只读一段。第一段历史估计证据相对于概率与季节的额外支持，后一段历史用实际概率的半平方损失差分配查询和采纳收益。同段多个命中平分一份收益。先依据查询净收益决定是否付费，再依据命中词在过去的收益允许或拒绝更新。只要缺失、放弃或拒绝，原预测逐位保持。

在重复使用的 1,067 条校准记录中，264 组提案有 78 组给词，186 组主动停止。真实反馈组在可筛选任务上没有正收益查询，因此最终发出 0 次，七项等权宏 F1 保持 75.8116%。强制发出请求并保留读后拒绝权为 75.8415%，强制发出且取消拒绝为 74.5938%，按历史误差直接取词为 76.2043%。真实反馈相对上述最后两组分别为 +1.218 个百分点（配对时间块区间 +0.444 至 +2.034）和 −0.393（−1.074 至 +0.199）。零请求的等预算、遮蔽组没有独立证据价值。此处能证明的是拒绝一批有害动作有效，不能据此说自主提问优于自动方法。

按模型之前提出的公司公告与央行主题分开补库。第一批全文对照没有使用新增库。[SEC 8-K 索引](https://huggingface.co/datasets/ZipLime/sec-8k-events) 固定版本及文件摘要，只读可确认接收时刻的 2.02 事项，去掉估计时刻及修正件，延迟一小时，保留 8,655 个机构的 205,715 条记录。它是事后恢复的公布时间及频次，绝不把它当作公告正文或实际盈利数字。[美联储公告](https://www.federalreserve.gov/newsevents/pressreleases/2020-press.htm) 和讲话按官方索引单条缓存并记录缺项。新数据只在后续实验中使用。

## 按原预测与备选类别提出具体例外

```bash
bash run.sh value_exceptional.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_exceptional.py write --physical=0
bash run.sh value_quarry.py
bash run.sh value_scoperead.py fit cal
bash run.sh value_scopetrade.py cal
bash run.sh value_diagnostic.py scope agent agent routine theory scramble ordinary contrast automatic no_scope no_scope_same force no_veto always same_previous same_heading matched_automatic
```

使用同一 9B 写出容易混淆的两类事件、时点或持续时间改变、信息修订的搜索词。对每个预测和备选类别，等量提供无提示、历史超额错误词、打乱后的错误词和常用词，保留模型拒绝权。264 个位置中 240 个不同提示，全部给出查询。投递仍由自主策略基于历史搜索收益决定。用早期的原始概率、时点、提前量和季节估计匹配概率，仅对已经命中的段落计算超出预期的份额。可用材料中有明确覆盖预测时段的区域或航空预报时优先检索这部分，其余时点仍可检索一般的及时报道。它是人工定义的检索条件，对照去掉该条件。不能把时段筛选单独归为模型的贡献。

重复校准的七项等权宏 F1 为 76.1122%，相对同一常规预测 75.8116% 高 0.301 个百分点，主块长 8 的区间为 −0.276 至 +0.955。以三种子多数决定计，改对 7 条、改错 11 条。9B 对比打乱反馈高 0.925 个百分点，但相对没有线索仅高 0.348（−0.224 至 +1.005）。同一批 242 次请求改用前一个不同决策时刻的原文为 76.1039%，自动词组库择一为 76.1105%，只用历史误差词为 76.3458%。同一查询仅保留所选文章的标题词为 75.8116%。模型相对同预算自动库择一仅 +0.002（−0.463 至 +0.409）。美股在该臂上贡献主要涨幅，带来检索独立增益的证据仍不足。区间只描述历史校准，不能用于确认筛选后的最佳方法。

## 及时事件、历史收益与原样回退

```bash
bash run.sh value_boardtext.py
bash run.sh value_tickbook.py
bash run.sh value_cellmotion.py
bash run.sh value_transit.py
bash run.sh value_immediate.py fit cal
bash run.sh value_foregone.py cal
bash run.sh value_turnstile.py cal prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_turnstile.py cal write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_turnquery.py cal embed --physical=0
bash run.sh value_turnquery.py cal link
bash run.sh value_turntrade.py cal
bash run.sh value_diagnostic.py turntrade agent agent routine novice scrambled gains statistical same_auto target previous always
```

- 797 篇美联储官网公告与讲话全部完成下载。653 篇按官方时间加 1 小时，142 篇在页面标注的修订日之后才允许查看，2 篇无法核对时钟被剔除。共 792 篇进入历史时点索引，3,846 个片段。正文包括官方 HTML 文章，排除附件、视频和外链，不保证能还原当天网页的每次编辑。对当天公布版本，另将发布前最后的可用报价和发布约一小时后的首个报价同时与决策时刻核对。缺报价、事后编辑、反应尚未公布均不得计算该反应。预计延迟不能证明真实接收时间。不宣称新闻造成价格变化。
- 为 9 种报价构造完整的五分钟序列。按固定美东标准时的原始报价分钟结束后等待 5 分钟，再预留 1 分钟。所查询时段缺报价或超过原 10 分钟容忍度则不读。时间戳重复的报价不能当作两次变化。对同一常规信息源的再读另做标记。处理 1,028 个配有两次雷达扫描的历史时点，在三个同心带和八个方位度量回波变化。径向变化也可能来自回波生消，不能视为真实风速或未来降雨。
- 7 项任务合计 363 个可选视图。每个视图只列第一段训练历史有足够覆盖的材料。日历、常规概率、提前量与窗口用来估计测量的预期值。固定原概率，以正则化多项逻辑模型的一步得分更新估计每个新量的边际作用。保留未经校正、读取整版、符号一致和连续目标对照。校准前一段的已结束预测用于训练动作收益。用与放弃及上一期可用材料的两种配对收益，以及原始拟合段两个时段是否同向、后续拟合段的宏 F1 给出候选。命中同一时刻的原始材料时才可采用。语义检索对明确代码和时段增加核对，未指定指标时仍会按历史收益择项。这个规则不能保证人工意义上的完全匹配。
- 92 个不同提示产生 132 个查询位置，无解析失败。主组发出了 448 个请求，其中 125 个没有对应目录项，另有 117 个没有可用读数，206 个命中，读后拒绝 33 次，实际改变概率 173 次。以多数投票看仅纽约改变类别，3 次改对、12 次改错。7 项等权宏 F1 为 75.2251%，比原预测低 0.586 个百分点（−1.165 至 −0.067），比同位置统计排序低 0.567（−1.492 至 +0.313）。打乱反馈结果相同。用普通任务描述作查询的组为 76.2544%，但该组 320 个请求未命中目录，不能称其等阅读成本。配对时间块区间来自重复使用的校准集。
- 逐条核对纽约的多数投票，错误新增 9 个雨天并漏报 3 个雨天。多次证据只报告前半天的可测降水，未区分雨、雪或后半天才下的雨。美股 125 次无法定位来源，包括把代理行情误指为指定交易所期货。这些缺陷应在发送或采纳之前识别，保留失败成本与原样回退。

## 局部证据的作用范围与检索后再提问

```bash
bash run.sh value_subevent.py fit cal
bash run.sh value_subcontrast.py cal
bash run.sh value_diagnostic.py subcontrast agent_subset agent_subset routine agent_typed agent_direct previous statistical_subset blind
bash run.sh value_tutor.py cal prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_tutor.py cal write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_tutorlink.py cal embed --physical=0
bash run.sh value_tutorlink.py cal link
bash run.sh value_tutorpay.py cal
bash run.sh value_tutortrial.py cal
bash run.sh value_diagnostic.py tutor agent agent routine blank permuted statistical same_primary same_auto previous blind no_abstain no_veto
```

先冻结原检索，把问题的完整结果记为 Y，材料覆盖区间内的结果记为 C。在已结算结果中估计 T[y,c] = P(C=c | Y=y)。若当前材料对 C 的对数似然增量为 d，给 Y 的对数权重为 log(Σ T[y,c] exp(d[c]))，归一化后更新。假设区间内的影响可沿历史条件比例传递。未覆盖的概率质量仍然保留。只含一个结算时点的分类维持原映射。另测拆分非目标现象、强弱和平均读数。预测区间与公告区间相邻但不相交时不允许直接当成其子区间。时间干预有意换入旧读数。纽约前段可对齐历史里，84 个有雨日中有 30 个只在后半天出现标签意义下的雨。保持发送请求不变，校准宏 F1 从 75.2251% 到 75.2852%，区间差 +0.060 个百分点（−0.180 至 +0.330）。拆分现象为 75.3301%。没有可靠提点。

随后把上次搜索词、实际返回的指标或无法定位的原因交还 9B。允许根据历史得失自主改写，并提出同一份材料中另一个可能推翻判断的字段。检索后估计两个字段对首选和备选项的影响，同向才合并。无第二字段时仅评估第一个。备选词由相同归档、相同向量库匹配，仍可能误将相近字段或指数当作同一事物，不能把技术命中都视为语义准确。112 条不同提示，132 处使用，117 处格式有效，15 处无效。主组 22 个位置中有 1 个格式失败，涉及旧金山 187 个校准样本，全部保留在对照内。

主组最终 88 次请求，77 次命中，31 次更改概率，按多数决定改对 0 条、改错 3 条。固定常规背景 75.8116%，主组 75.6864%，相对原预测 −0.125 个百分点（−0.342 至 +0.056）。用相同查询位置、去掉读后拒绝权，只用主字段为 75.8170%，替换为统计选择的第二字段为 75.6174%。两组与主组的比较还包含拒绝逻辑差异。真实反馈与打乱反馈的分类相同。此轮拒绝加入主模型。原始日志、输入、预测、差值和负结果均保留。

## 语义方向约束与当前判断可改变性

```bash
bash run.sh value_polarity.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_polarity.py write --physical=0
bash run.sh value_dissent.py cal
bash run.sh value_direction.py cal
bash run.sh value_diagnostic.py direction agent agent routine complete empirical previous matched_auto matched_direct same_empirical agent_proper no_evidence post_support
```

在未看到当前读数时给 9B 描述目标、字段含义和相对时点，让它分别判断读数偏高及偏低时支持哪些结果。交换类别顺序再问一次，仅保留同向交集，并去掉高低读数同时支持的结果。492 个字段问题、984 次回复，2 次格式无效，81 个问题留下至少一个方向。模型仍会把单独的雪当成雨的支持，也会把近期下过雨解释为还会下，交换顺序并不能排除系统性误解。

在已结束的前一阶段检验概率损失、宏 F1 和相对前次读数的价值。只有假设读数变动一个对数单位可以改变任一基础种子决策时才发出请求。采纳时要求相对于历史边际和以常规背景为条件的读数偏差同号，并由支持或质疑当前结论的历史损失决定放弃。各组共享已冻结的强自动检索结果，新增请求量不含原来 204 次请求。独立只用常规预测起步的版本也保留。

| 1,067 条训练校准 | 七项等权宏 F1 (%) | 新增请求 |
|---|---:|---:|
| 只用固定常规背景 | 75.8116 | 0 |
| 既有强自动检索 | 76.9011 | 0 |
| 强自动检索后加方向约束 | 76.6790 | 97 |
| 同位置自动选择字段 | 76.0765 | 97 |
| 同字段换用经验方向且不额外拒绝 | 76.8239 | 97 |
| 同字段换成上一时刻 | 76.5788 | 97 |
| 隐藏新增读数 | 76.9011 | 97 |

相对同位置自动选择增加 0.603 个百分点，块长 8 区间 [0.017, 1.279]，相对原强自动检索降低 0.222 [−0.525, 0.067]，以多数票计 0 次改对、8 次改错，精确 McNemar p=0.0078。纽约 5 条均为 KLGA 过去三小时的雨码，休斯敦 3 条均为 SPC 第二天的区域覆盖量。发行时间都合格，但无法单独确认目标地点、时段内的事件。只保留支持原结论的动作可到 77.0481%，它在使用过的校准记录上筛选，不能作为独立证据。全组不予晋级。

## 从完整有效期恢复外部材料

```bash
bash run.sh value_terminals.py
bash run.sh value_aerodrome.py
bash run.sh value_broadcast.py
bash run.sh value_lexicon.py
```

按照 [IEM 的美国国家气象局原文档案](https://mesonet.agron.iastate.edu/info/datasets/afos.html) 获取 9 个机场 63 个历史分包，共 77,865 条原始公报。下载可加 `--offline` 校验现有缓存。网络返回的字节散列、成员内容和顺序、原始地址和下载耗时分开记录。新适配器仅向已有的统一策略提供一类带时效的材料。没有针对某个城市改分类规则。

沿用半小时可见延迟，取档案时刻和正文签发时刻中较晚者，严格早于截止才可用。新修订只能从当时可见的版本中取，时钟矛盾、同一时刻出现冲突版本、缺报都直接放弃。根据 [航空气象中心的预报说明](https://aviationweather.gov/help/data/) 恢复原始首段，以 FM 分隔主要天气变化，临时与概率段单独保存，末项在公报原始有效期结束时终止。旧索引把首段当作观测，往往只留下变化组，最后一段可能无截止时间。本版的摘录对照在同一份完整文档上去掉首段和起始在窗口外的段落，仅近似旧版，不复原旧版所有差别。

在 9,333 个机场和决策时刻组合中，9,240 个在截止后 24 小时存在可用材料，6,921 个覆盖全部 24 小时，其中各时点并非独立。1,927 个只与相邻时段有交集。严格组另外要求与原标注时段相交。例外处理只剔除文尾标准的修订服务说明，保留原文，恢复 106 份时点材料。天气代码出现不等于地面事实，未出现也不保证天气现象一定不会发生。相邻时段只作为相关背景，所有评价时钟维持不变。

新目录共 366 个条目，包含带时段的原始预报、已发布文章的首个归档片段和可定时的观测。文章保留全文索引，当前实验只查每个通道最新一份的首段。可搜索用语按最早训练段出现不少于 6 个时点保留，最多 96 个。数值项高低以上一训练段的四分位边界为准。每种通道和目标分别让同一 9B 在无反馈、真实反馈和同主题置乱线索下生成一组可替代词或放弃。不允许把看到当期回复后的词重新用于同一请求。当前版本采用词面匹配，能提出目录外的词，但没有对应内容时无法获得可信读数。

## 在读之前给可能的回答定价

```bash
bash run.sh value_antecedent.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_antecedent.py write --physical=0
bash run.sh value_odds.py fit cal
bash run.sh value_option.py cal
bash run.sh value_bidbook.py cal
```

这组方法验证两个限制能否减少无用查询。第一，查询前的预期概率必须等于原有概率。第二，只用已经结算的较早记录给一次请求和两类应答定价。先在最早训练段估计某报告包含一组词的概率 μ，以及在原预测、季节和提前量相近时词组对类别 c 的条件对数优势比 θ。单步带正则的得分估计裁剪到 [0, 2]。令 p 为原预测给 c 的概率，v 为其余类别下的出现率，已知

```text
h = v exp(θ) / (1 + v expm1(θ))
μ = p h + (1 − p) v
```

分别按 h / v 和 (1−h) / (1−v) 调整该类别赔率，其他类别比例保持。按 μ 混合两种可能的后验可逐类别还原原预测。用原有滚动决策和这两个潜在后验计算读前期望决策收益。该约束只保证阅读器内部一致，不等于外部事件必然有价值，且历史上单边拒绝更新的策略可改变平均概率，另设不拒绝组核对。实际没有有效报告时两类更新都不执行。

训练段后部按时间验证每组提案，用相对保留原预测与上一时刻材料的损失改善、宏 F1 改善决定是否检索。按是否出现查询内容分别记录继续采用的收益。以强自动检索的固定结果为起点，新材料至多增加一次付费。提问失败、有效文档中未提及、报告缺失和读后保持四者分开记录。出现候选中的一个词即可确认，未出现则要求所请求的所有字段均可见。基于归档的读取不能代表通用互联网即时搜索。

```bash
bash run.sh value_diagnostic.py quote agent agent routine complete ranked single local blank scrambled same_ranked equal_ranked post_none same_all_ranked previous no_terms excerpt strict_clock naive agent_from_routine
bash run.sh value_binding.py cal
bash run.sh value_diagnostic.py binding trained_binding trained_binding routine complete agent auto_binding same_binding past_binding trained_literal trained_scoped trained_explicit repair_binding
```

450 个提案，实际 448 个不同提示。真实反馈下的 150 条中有 62 条能查到词，56 条放弃，20 条格式不合，12 条未定位。原始 83 次请求有 26 次在提到 NSXUSD 过去五分钟时查了 240 分钟的 AUDJPY 或 720 分钟的 USDJPY。初版只沿用字段名。修正版本在查询前同时核对显式代码和时段，不符合时不发送。不同对象与不同时间在此批重合，不能把两次收益相加。精确词面对照还要求词面逐项匹配。它会拒绝部分本来有用的复合词，也不能判断所有语义冲突。各项均沿用首次生成记录。

| 相同 1,067 条训练校准 | 宏 F1 (%) | 追加请求 |
|---|---:|---:|
| 最早强自动检索 | 76.9011 | 0 |
| 初版自主查询 | 76.2994 | 83 |
| 同日自动检索 | 76.3008 | 83 |
| 原查询遮去新证据 | 76.9011 | 83 |
| 同主题无反馈 | 76.5322 | 61 |
| 同主题轮换反馈 | 76.7059 | 54 |
| 对象和时间绑定 | 76.7655 | 57 |
| 绑定后同一日期自动检索 | 76.4851 | 57 |
| 同报告改用统计词 | 76.7402 | 57 |
| 对象和时间再加精确词面 | 76.9919 | 32 |

修正对象和时段比初版 +0.466 个百分点，配对区间 [−0.066, 1.142]，相对强自动 −0.136 [−0.606, 0.283]。只留下明确词面后比原强自动高 0.091 个百分点，全部 32 次请求均为纽约一个机场。严格按标注时段与允许相邻时段的初版结果在此轮相同。仅保留变化组及文章标题会比原初版高 0.151 个百分点，区间 [−0.113, 0.437]。这些结果不能归为完整原文的独立作用。

## 重新核对基础预测器，单列观测日历

```bash
bash run.sh value_entrant.py
bash run.sh value_expansion.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_expansion.py write --physical=0
bash run.sh value_laboratory.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_laboratory.py write --physical=0
bash run.sh value_supplier.py
bash run.sh value_ledgerday.py cal
bash run.sh value_diagnostic.py ledgerday skill skill routine complete calendar prior placebo previous hidden minimal
```

旧版的额外负对照筛选使用过信息探针的树模型。树模型在拟合后段的日经置换 p=0.168。现方案起点为已保存的常规预测，另外核对它在相同日期的实际 κ、平衡准确率和 10,000 次保持边缘分布的置换结果。早先的实验和筛选保持不变。日经新旧两种检验所用模型不同，不可直接据此宣称算法进步。数据明细在 `discovery/published/preflight.csv`。

| 任务 | 数量 | κ | 平衡准确率 (%) | 置换 p |
|---|---:|---:|---:|---:|
| 纽约 | 234 | 0.470 | 73.52 | 0.0001 |
| 旧金山 | 234 | 0.411 | 66.86 | 0.0001 |
| 休斯敦 | 234 | 0.422 | 71.63 | 0.0001 |
| 标普 | 154 | 0.232 | 46.19 | 0.0001 |
| 日经 | 154 | 0.455 | 63.79 | 0.0001 |
| 肺炎与流感死亡 | 43 | 0 | 93.80 | 单一类别，负对照 |
| 流感阳性 | 52 | 1.000 | 100 | 0.0001 |

9B 在未加入具体价格例子时拒绝全部行情请求。再向提案器提供三种条件，分别是无反馈、早期条件误差和反向或错配线索，允许继续放弃。新旧提示还改变了任务表达，不将两轮之差归为纯训练效应。三组联合请求新增三个标识。无反馈版本包含欧元兑日元，真实反馈版本包含布伦特和欧元区股票。按 [HistData 发布规则](https://www.histdata.com/f-a-q/) 恢复已有代理行情的相同时钟。新增布伦特和欧元兑日元在 666 和 679 个历史截止点有最近报价。欧元区股票下载返回 2019 年不完整及其后三年无压缩包，不填入其他价格。所有策略共享新库。系统只从明确的公开连接器获得查证过的资料，模型产生的自由文本不能直接启动任意请求。

日历模块在已结算的每段都见到同一类排期，而且所有对应结果均为同一类别时，才学习这种观测规律。原概率折作一个伪样本。训练历史有 26 条日经记录与当时可见的日本节假日相交，两段均只出现不超过波动门限的结果。没有根据持平日期反查再添加休市标记。[东京交易所事后说明](https://www.jpx.co.jp/english/corporate/news/news-releases/0060/b5b4pj000003r769-att/trading_system.pdf) 记录 2020 年 10 月 1 日停牌决定在当地 08 时 36 分，该次预测截止时无法知道，不作为可检索输入。

按相同 1,067 例校准，查日历 44 次，有两次调整概率，按多数决改对 1 条、改错 0 条。七项宏 F1 从 76.9011% 到 76.9940%，相对强自动 +0.093 个百分点 [0.000, 0.244]，相对固定常规 +1.182 [0.205, 2.218]。无反馈、真实反馈、扰动反馈及普通日期匹配逐条一致。收益归于可见的日历信息，不能证明自主检索有独立增益，也不能用它说明真实交易日走势可以预测。

## 让搜索词决定实际阅读的字段

```bash
bash run.sh value_tickets.py
bash run.sh value_swap.py fit cal
bash run.sh value_tuition.py cal
bash run.sh value_paid.py cal
bash run.sh value_diagnostic.py edition agent agent routine complete calendar global single local prior placebo same_global equal_global raw_same_global post_open hidden previous strict excerpt agent_trigger agent_extent agent_on_routine agent_without_new
```

复用已生成的查询，行情必须同时给出资产、时长和涨跌方向，遇到歧义即放弃。终端预报只接受原始正文中实际出现的编码。出现与否、覆盖时长或相对历史振幅由同一历史反馈选择。保留与强制采用共享同一份材料。没有内容时按原概率返回。每个时点允许在最强常规自动方案上额外读一份。前次材料替代保留旧时间戳，遮蔽组保留请求、来源、发行时间和是否收到，移除正文和价格产生的增量。

1,067 例重复使用的训练期校准结果如下，单位为百分数，差值为自主方案减该行的七任务等权宏 F1 百分点，括号为块长 8 的逐对 95% 区间。改对与改错为三种子多数表决相对该行的次数，不用这些探索区间认定显著性。

| 方案 | 宏 F1 | 差值 | 改对 / 改错 |
|---|---:|---:|---:|
| 固定常规 | 75.812 | +1.141 [0.005, 2.318] | 20 / 20 |
| 强自动加日历或屏蔽这次追加内容 | 76.994 | −0.042 [−0.579, 0.454] | 8 / 7 |
| 自动选词独立决策 | 75.545 | +1.408 [0.629, 2.236] | 20 / 8 |
| 同日期同预算自动选词 | 76.617 | +0.336 [−0.244, 0.981] | 9 / 7 |
| 强制采用本次查询 | 76.400 | +0.552 [0.258, 0.855] | 10 / 0 |
| 自主查询并允许拒绝 | 76.952 | 0 | 0 / 0 |

132 次查询中，纽约 41 次、休斯敦 49 次、标普 42 次。85 次改动概率。读后允许拒绝有价值，但新增三类请求合起来没有超过最强自动方案。无反馈选词为 76.625%，扰动反馈为 76.877%，前一份报告为 76.761%。同一份报告由自动方法选字段得到 76.845%。目前无法将提升单独归功于自主选词、新闻正文或扩大行情库。

## 联合检索时，追加证据能否验证前一条判断

```bash
bash run.sh value_routes.py fit
bash run.sh value_routetime.py
bash run.sh value_atlas.py
bash run.sh value_witnesses.py fit cal
bash run.sh value_caucus.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_caucus.py write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_voices.py embed --physical=0
bash run.sh value_voices.py resolve
bash run.sh value_convene.py
bash run.sh value_plenary.py cal
bash run.sh value_diagnostic.py plenary agent agent routine complete calendar one none past open catalogue shuffled fresh question diverse equal_fresh equal_repeat equal_all equal_issued equal_topic post_open force_search use_agent use_fresh
```

先复用已有的全部材料预测，检查风险排序。每个时点只参考之前的分布和当前预测，同一时钟不互看。离线已发布信息的排序映射回固定常规分布后，AUROC 从 85.493% 升到 87.518%，宏 F1 从 75.812% 降到 75.599%。离线多源读取不受单次行动预算限制，仅诊断可用信息。

这一轮允许原自动方案之后最多查三个不同的来源。联合目录含 425 个任务与视图组合，覆盖 7 项。统一记录原文、预报或历史报价的既有凭据。视图是发布记录的一种读法，多份字段可能来自同一物理来源。不同发布标识并不保证证据独立。搜索次数是触发联合检索的时点数，字段数按请求条数计，成本按目录声明的引用数计，另记实际命中。标题、数值、原文长度及算力成本不等价，日期成本匹配不会抹平这些差异。

9B 按当前首选与竞争类别规划，分别使用开放提问、只展示目录、附早期两段的同向纠错和时移反馈、轮转错配反馈。后三组共享训练筛选后的提示目录。20 个类别对共 80 个独立提示。真实反馈组 19 组格式有效，1 组超预算。三条短语用分号分隔，模型可少写或直接停止。真实反馈初步解析 56 个字段，精确或唯一补全后 51 个。语义近似将流感比例匹配到央行利率的查询被拦下。模型没有在这些提示直接输出 STOP，放弃由下游效用训练产生。检索器使用本地 Qwen3-Embedding-0.6B 及字面重叠。配置、候选和计划均在读取本轮校准答案前固化。

对联合结果估计带正则的多分类对数几率更新，保留测量间的相关性。历史订阅须在预测损失、时移比较和宏 F1 上通过筛选，还要有可能越过当前分类边界。读取后，历史同向修正若无收益，回到原预测。拟合段的同一数据参与了提问、付费和读后训练，这里的反馈只作训练。无内容对照只保留请求、来源、时间和可用性，所有内容的增量置零。统计方法和 9B 共用目录和读者。

| 训练期重复校准 1,067 条 | 宏 F1 % | 联合检索减该行，百分点与块长 8 的 95% 区间 | 改对 / 改错 |
|---|---:|---:|---:|
| 固定常规 | 75.812 | +0.729 [−0.362, 1.818] | 23 / 28 |
| 保留强自动和日历，或取消联合读取的全部内容 | 76.994 | −0.453 [−1.034, 0.086] | 8 / 12 |
| 用问题自动检索 | 77.030 | −0.489 [−1.093, 0.071] | 8 / 13 |
| 历史时效收益排序，同日期同费用 | 76.459 | +0.082 [−0.736, 0.866] | 8 / 8 |
| 只给提示目录 | 76.747 | −0.206 [−0.649, 0.207] | 7 / 6 |
| 错配反馈 | 76.510 | +0.031 [−0.445, 0.454] | 12 / 6 |
| 只读首项，重新学习是否付费 | 77.120 | −0.579 [−1.303, 0.200] | 7 / 8 |
| 对有候选的时点强制查 | 75.942 | +0.599 [0.042, 1.220] | 9 / 3 |
| 禁止读后保留 | 76.434 | +0.107 [−0.194, 0.388] | 4 / 2 |
| 联合检索 | 76.541 | 0 | 0 / 0 |

151 个时点，371 个请求，440 个引用计费单位，311 个有可用字段。等费组核对每个时点的请求数和费用明细，多次匹配到本组的同一字段会缩小可比较范围。相同请求中用自动方法重选读法与主组输出一致。单独首项 91 个时点，涉及不同的搜索决策，不能把 0.579 解读为同日期追加两份材料的净损失。区间都是探索性逐对区间。

## 反例检索及其实际调用情况

```bash
bash run.sh value_priceread.py cal
bash run.sh value_diagnostic.py followups agent agent one first_learned first_two_learned first_open first_keep second_learned third_learned full_open full_old
bash run.sh value_facets.py
bash run.sh value_sense.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_sense.py write --physical=0
bash run.sh value_qualifier.py
bash run.sh value_subtype.py fit cal
bash run.sh value_stipulate.py cal
bash run.sh value_diagnostic.py stipulate agent agent routine calendar global plain wrong equal_global same_global post_free post_none force_search taught_affirm same_taught_affirm same_taught_combined edit_affirm past
bash run.sh value_resubmit.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_resubmit.py write --physical=0
bash run.sh value_clausebook.py fit cal
bash run.sh value_renewed.py cal
bash run.sh value_diagnostic.py renewed agent agent routine calendar global initial skip stat auto structural misled same_global equal_global same_stat same_skip same_structural same_misled post_free past hidden on_routine
```

固定 151 个购买时点，其他材料即使被遮蔽仍计成本。只用首项 76.8345%，前两项 76.6824%，使用全部 76.5408%。全部相对首项的宏 F1 差 −0.294 个百分点 [−0.737, 0.075]。相对前两项 −0.142 [−0.282, −0.036]，多数票改对 0 条、改错 3 条。这个区间只作训练诊断，未校正多个探索性比较。

纽约从无雨改成有雨的五次错误都出现在有雪或冰冻描述的日期。此前更早的 585 个训练时点中，预报提到冰冻类现象且未提雨、阵雨和雷暴的 56 天，只有 2 天符合目标。与后者同时出现的 37 天中，15 天符合目标。此处的计数仅用于检查错误成因。将上述现象用作调研方向后，这段校准历史不能证明后续算法独立有效。根据[美国气象局 PFM 规格](https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf)的 3.10 至 3.14 节，从原始发布版补充 12 小时积雪量和微量积雪，按结束时刻解释整段量，天气类型按三小时栏所标时点读取。空白只表示没提及。所有类别、发布服务和数据集用相同的查询接口、判据和更新程序。

第一次让 9B 为每个来源和假设分别写支持词与反例词。228 个提示中 203 个匹配、14 个未匹配、11 个主动停止。真实反馈的 38 对中 35 对重叠，其中 16 对去重后丢失了所有支持词。第二次冻结第一问，先统计第一问没命中的已结算案例，再要求 9B 根据该部分历史预测落差改写反例，不允许重复第一问。108 个提示位置，101 个不同的实际请求，80 个位置匹配，22 个停止，6 个格式或匹配失败。没有结果的时点和不搜的时点仍计入总分。只有早期训练记录影响提案，随后一段估计是否值得搜索。发布前对匹配训练表达和预测类别相同的估计直接复用。

将同一发行物的回答分成没有提及、不同强度的支持、不同强度的反例及两者并存。先估计每种回答的条件概率和历史得分，再解出共同的对数几率偏移，使各个可能回答加权后的预测恢复搜前概率。用滚动分类规则评估预期价值，读后可直接保留。原始时间和可用性不参与生成的打分。证券报价按原始可复核端点计费，公告按份或公告主题计费。账单保存查询、收入词、反例词、发行时点与原件摘要。统计匹配组按相同时点、相同账面成本查找，单独保留指定相同文档的对照。

| 训练校准组 | 宏 F1 % | AUROC % | 第二次改写相对该组的宏 F1 百分点与 95% 配对区间 |
|---|---:|---:|---:|
| 保留强自动与日历 | 76.994 | 85.952 | −0.416 [−1.117, 0.191] |
| 自动选词 | 77.076 | 86.222 | −0.498 [−1.388, 0.298] |
| 同日期同费用自动 | 76.333 | 85.894 | +0.245 [−0.720, 1.250] |
| 同文档自动 | 76.699 | 85.896 | −0.121 [−1.079, 0.880] |
| 首次独立提问 | 76.597 | 85.970 | −0.019 [−0.754, 0.627] |
| 只取支持项 | 76.723 | 85.938 | −0.145 [−0.631, 0.224] |
| 只排除已用词 | 76.633 | 85.859 | −0.055 [−0.711, 0.610] |
| 错配条件反馈 | 76.827 | 85.907 | −0.249 [−0.762, 0.237] |
| 第二次改写 | 76.578 | 85.906 | 0 |

首版相对同日期自动 −0.114 [−0.656, 0.559]，相对不读新材料 −0.397 [−0.803, −0.007]。第二次改写 122 个查询中有 3 个没有可用结果。纽约召回的 20 项都是 KJFK，另外 102 项是历史价格区间。模型写出了降雪词，实际没有选中那份当地预报。错误减少无法归因于生成了更准确的词。以上只使用训练期的 1,067 条重复校准记录。

## 只在支持和反例的历史响应可以区分时复核

复用经反馈改写的查询，分开统计只出现支持、只出现反例、同时提到、均未提到四种回答。缺报单独处理。两组各有至少三条，且支持组命中率的 Wilson 下界大于反例组上界，才考虑复核。1.96 用于收缩，不构成检验显著性的依据。搜前估计取得各回答的概率及其改判机会，以单位成本排序，允许不搜。搜后只对单独命中反例且原预测高于反例上界的时点作有界修正。

```bash
bash run.sh value_boundaries.py cal
bash run.sh value_rebuttal.py cal
bash run.sh value_diagnostic.py rebuttal agent agent routine calendar previous_global previous_agent stat global local equal_global same_global equal_stat equal_auto equal_misled structural misled past cooccur union hidden pre_always minimal
```

训练期校准中有三个符合规则的查询。纽约气象台第一组 126/252，第二组 4/63。另两组为 KIAH 和 KHOU。七项共 36 次额外调用，1 次缺报，32 次取得回答但保留预测，3 次修改概率。相对相同强预测之前的类别变化集中在纽约，改对 2 例，改错 0 例。固定购买记录遮掉回答后，原样恢复强预测。放开搜前机会条件增加到 452 次，未增加分类收益。

| 训练期校准对照 | 反例复核的宏 F1 差，百分点 | 配对块长 8 的 95% 区间 | 多数票改对 / 改错 |
|---|---:|---:|---:|
| 固定常规 | +1.314 | [0.337, 2.351] | 17 / 16 |
| 强自动与日历 | +0.132 | [0.000, 0.313] | 2 / 0 |
| 上轮自动选词 | +0.050 | [−0.585, 0.687] | 8 / 7 |
| 同日期费用自动选词 | +0.153 | [0.022, 0.317] | 3 / 0 |
| 同日期费用自动查询 equal_auto | −0.067 | [−0.219, 0.000] | 0 / 1 |
| 同文档自动选词 | 0 | [0, 0] | 0 / 0 |
| 读取上一份报告 | −0.135 | [−0.395, 0.071] | 1 / 3 |

本轮宏 F1 77.1256%，AUROC 85.9676%。与上轮自动选词比较，AUROC 低 0.255 个百分点 [−0.500, −0.048]。这些未做多重校正的区间只用于解释反复查看过的训练现象。不能将强预测已取得的优势归给生成词或反例复核。

## 直接将多项材料与背景一起预测

```bash
bash run.sh value_joincheck.py fit cal --preflight
CUDA_VISIBLE_DEVICES=2 bash run.sh value_joincheck.py fit cal --physical=0
```

先检查共同状态读者和冻结常规预测的预检结果，两者都通过的任务才允许加入材料。保留相同的历史预测状态和表格模型，分别依靠更早时段的标签相关性、与历史误差的相关性、两者几何均值挑选 4 或 16 个字段。按较早观测的分布归一化，排除高度重复字段。直接出概率、平均混合和相对原状态读者的增量分别记录。原状态读者直接使用已有预测。这个信息诊断允许读多项材料，不能和单次查询按相同成本比较。

相同 1,067 条训练期校准上，按标签相关性购买 16 个字段后，半数混合的 AUROC 从 85.49% 提高到 87.09%，宏 F1 从 75.81% 降至 74.62%。扣除状态读者的改动再加回一半概率差，宏 F1 为 75.95%。这说明增益依赖决策和原先校准，不能仅据概率排序宣称精度变好。

同一时期标普 148 条样本中，有 36 条涨跌幅超过 1%。三种子多数决的固定常规报出 28 条，其中 16 条实际超过阈值，6 条方向也正确。强自动与日历报出 48 条，24 条实际超过阈值，12 条方向也正确。将一次方向报错同时当作一次漏报和一次误报会掩盖风险幅度判断的贡献。此处只拆解原三分类错误，不更改任务定义或主要指标。

## 让证据只影响它能区分的类别

探究一条外部事实能回答哪个子问题。对任意原有标签集合列出两个互斥的非空子集 A、B，合并同一划分的反向副本。二分类只有一问，三分类有六问。例如只判断正常波动与大幅波动，保留两个方向的相对赔率。只判断上涨与下跌时保持正常波动的概率不变。两个组外的概率、各组内比例在所有更新中都保持不变。所有任务使用同一个程序，仍预测并评估原标签。

- 每条外部预测按原时区与真实可见时间读取，另加入同一预报中共现的量值和天气现象。市场路径保留原时间戳、五分钟发布缓冲与额外一分钟，排除三条常规报价及过期、稀疏的时段，计算每段原始数值、方向与波动。行情开销同时记录所需的价格栏数。
- 同一版本的完整文章只计一次，按时间过滤到达前可见的版本，再按距离当时的时间衰减。每个搜索词的文档占比由获准访问的文件计算。新闻的不同版本是否有共同稿源仍可能无法识别。天气预报只取有效时段内的文字，区域讨论等未结构化材料不能据此认定为已发生的结果。
- 新索引有 45,749 个文档视图，包含 16,817 篇新闻、15,004 份气象讨论和 792 篇美联储公告及讲话。原文来源已有，改动为重新处理正文、有效时段与重复切块。全球词表只用于内部寻址，公开的词、排序和频次由第一段训练历史发现。每次查询有资格访问的发布者和版本都保留散列。提及比例等于零只表明已有文本里没有这个词。没有发布记录时返回缺失。
- 在第一段已结算训练记录上检验观察量与某个子问题的条件误差关系。对每个观察量保持相同历史预测，用一个带正则的一步对数几率更新，再在第二段逐条查实际概率得失。第二段不用于第一次出题。第一阶段的训练反馈显示 32 个提案中有 4 个第一匹配在下一段同时改善平方损失和对数损失，且方向一致、观测量足够。无反馈组为 7 个，直接原问题为 16 个。它们是提案位置数，不能当作独立的预测样本。
- 9B 根据原问题自由写主题和具体词，允许 STOP。早期材料示例不限制答案。收到第二段的实际返回、改对和改错后再作决定。另比较只有候选说明、打乱数字配属的提示。方案更新使用外部经验记录与提示，不更新 9B 的参数。有些生成问题会同时提到两个不同站点，单靠格式通过不能证明正确命中。全文索引中匹配到一个测量描述也不代表它能预测未来。

```bash
bash run.sh value_sensors.py
bash run.sh value_speechbank.py
bash run.sh value_partition.py fit cal
bash run.sh value_outline.py preflight
CUDA_VISIBLE_DEVICES=2 bash run.sh value_outline.py write --physical=0
bash run.sh value_earmarks.py check
CUDA_VISIBLE_DEVICES=2 bash run.sh value_earmarks.py embed --physical=0
bash run.sh value_earmarks.py resolve
bash run.sh value_inspection.py
bash run.sh value_recontact.py preflight
CUDA_VISIBLE_DEVICES=2 bash run.sh value_recontact.py write --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_recontact.py embed --physical=0
bash run.sh value_recontact.py resolve
```

### 第二段反馈后的同样本比较

```bash
bash run.sh value_portions.py cal
bash run.sh value_diagnostic.py portions agent agent routine calendar global blind placebo open lesson learned utility price_learned price_utility publisher_learned publisher_utility hidden past topic literal ignore_keep priority updated_forced
```

128 条首轮提案和 96 条二次提案均能解析，模型未主动发出 STOP。每条改写请求实际输入 353 至 904 个词元，输出最长 33 个，不存在截断。更新组 32 个位置有 19 个原样照抄，错配组 18 个，去掉反馈分数则为 8 个。标普的一些措辞仍然在追踪央行文章里的普通词。最终动作由历史实际得分、当前概率下改判的期望效用决定。搜后根据相同方向的历史失分决定原样保留。这里的放弃来自决策策略，不能归给生成模型主动拒绝。

训练期校准 1,067 条有 309 次搜索，38 次没有可用观测，35 次取得观测但保留预测，236 条改变概率。主组宏 F1 75.6006%，AUROC 85.3515%。差值均为主组减对照的宏 F1 百分点，块长 8，20,000 次时间配对抽样，不用来证明独立显著性。

| 对照 | 差值及 95% 区间 | 多数票改对 / 改错 |
|---|---:|---:|
| 固定常规或屏蔽新测量 | −0.211 [−1.023, 0.722] | 13 / 19 |
| 上轮自动选词 | −1.475 [−3.022, 0.093] | 23 / 29 |
| 不给第二段数字 | +0.989 [0.095, 2.052] | 22 / 7 |
| 错配第二段数字 | +0.188 [−0.299, 0.691] | 7 / 5 |
| 只用第一问 | +0.022 [−0.495, 0.605] | 8 / 8 |
| 同一比较下自动选收益 | −0.932 [−2.731, 0.995] | 24 / 31 |
| 同日期、同费用自动选收益 | +0.312 [−0.784, 1.542] | 28 / 16 |
| 同发布视图内自动选收益 | +0.523 [−0.323, 1.521] | 18 / 5 |
| 不允许自主保留 | +0.538 [−0.037, 1.091] | 4 / 5 |

调用按付费视图计。主组和同费用、同发布视图两组均有 837 个底层费用单位，另记录三个方案涉及的各 187 篇文章次。单位按既有接口计，不能从单位数推出处理时间或阅读长度完全相同。屏蔽组保持发起、收费和可用性，清零整个测量增量，不是看标题或时间后进行自由预测。反馈和搜索词的差值包含触发频率差异，无法单独证明选题或写词带来独立增益。

复核旧对照后，按原目标窗口实现的自动选词 `stipulate/global_strict` 为 77.2424%，高于前文的常用 `global` 77.0758%。后续保留严格版本作为更强对照。旧 `rebuttal/past` 替换实验有 77.2602%，属于机制检查。两者均为历史训练期探索分数。此次分组更新未超过固定常规，无法达到上述标准。

## 读原文的对照与可恢复推理

将每个历史时点可见的原始发布与当时可重建的数据表放在同一索引。第一轮根据开放提问、直接证据、易混淆事件、先行事件生成短语，另有固定问题和问题加常规摘要。发布目录只能在所用时间段过去后展示给提问者，之前统一用未展示目录的版本。搜索时根据用户目标时点过滤，查询可以在全文中定位，送入模型的一次阅读最多 1,500 字符。结构化视图的底层记录费用单独保存。

9B 只看到原目标定义、截止时刻、发布信息和片段，不显示检索者或查询。每个目标类别均可返回强证据、弱证据，也可返回相似但无法分辨或无关。另保留标题、发布机构和时间，移去正文后做独立阅读。使用同一冻结模型对选项的单词元分数，三训练种子共用，生成无额外随机性。无关组没有单独改写任务的预测逻辑。以输入散列复用全部重复请求，按小批提交到本地 SQLite，任务级结果另行验证。

```bash
bash run.sh value_byline.py
bash run.sh value_scout.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_scout.py ask --physical=0
bash run.sh value_finder.py early fit cal
bash run.sh value_bench.py early body header --inspect
bash run.sh value_stagecopy.py scan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_bench.py early body header --physical=0
CUDA_VISIBLE_DEVICES=3 bash run.sh value_stagecopy.py fit body header --physical=1
CUDA_VISIBLE_DEVICES=3 bash run.sh value_stagecopy.py cal body header --physical=1
```

`value_stagecopy` 在验证各段、各组的提示散列完全不重叠后才使用各自的缓存。先启动 early 的共享缓存或先完成该段。不得同时在两份不同缓存生成同一阶段。各阶段正文和遮蔽正文的请求数依次为 5,177/5,087、3,763/3,644、3,835/3,713。前期生成的 28 个主题与措辞组合有一条格式无效。可干预的 1,025 个校准时点中，有 695 个时点的三种目录提问取得完全相同的内容。另 42 条按约定保留负对照。这里是取证覆盖，尚不能从查询数量推断预测效用。

相关研究中，[TimeClaw](https://arxiv.org/abs/2606.05404) 使用历史经验构造可复用的分析流程，[CastWorld](https://arxiv.org/abs/2611.15262) 记录预测版本和工具使用，[Do Your Own Research](https://arxiv.org/abs/2610.01955) 用 Brier 回报训练搜索。因此，单独提出智能体有搜索能力、可以积累经验或按预测损失调整策略都不足以构成本项目的独特贡献。这里要求在相同发布版本、预算和估计器下分开证明获取事实及使用事实对误差的影响。

### 多项发布是否在两个时间段给出相同的改进

把同一个量按发布者和时间窗口分开，使用其他时段、其他视图的历史结果定方向。在后一个已成熟的拟合段核对概率损失与分类改动。发起前按历史可能回复计算改变决策的机会，可以不搜。发起后视图不足或方向冲突时可以保留原预测。重复来源不算两个独立发布者，两个来源也可能引用同一底稿。

```bash
bash run.sh value_replicates.py cal
bash run.sh value_repoll.py cal
bash run.sh value_diagnostic.py repoll confirmed confirmed routine strict delay_control calendar hidden shared time naive single past any search_always rank add_strict
bash run.sh value_rotation.py fit cal
```

在 1,067 个训练期校准时点，发起 191 次，有 52 次不满足取证条件，94 次取得信息后保留，45 次改变概率。七项等权宏 F1 为 75.426%，AUROC 为 85.438%。对比固定常规背景，宏 F1 低 0.386 个百分点，块长 8 的配对区间为 [−0.801, 0.002]，多数票改对 2、改错 7。对比严格窗口自动检索低 1.816 [−3.116, −0.637]。对比只取一份材料为 +0.119 [−0.539, 0.867]。不能据此断言多来源确认有效。

另外直接对已有联合预测做矩匹配，只使用严格更早的预测估计位置、协方差或条件期望。对常规预测做变换后宏 F1 为 75.977%，加入全部发布的条件残差组为 75.989%，这里两组的变换不同。联合预测与原常规概率直接平均在常规输入时 AUROC 为 86.574%，宏 F1 降为 74.585%。该检查使用联合输入，费用与单次检索不同，不能作为自主搜索的效果。所有区间仅描述反复使用的训练期。

### 已完成的前向训练反馈

同一查询有三个可以分别审计的量。阅读器给出每个类别的强弱证据、相似但不适用、无关的概率。用严格更早的样本把读数转换成相对原预测的对数几率增量。把增量从各类别中去均值，并限制绝对值不超过 1。只用早期历史拟合第一次转换，在第二段 1,105 个预测中记录它相对保留的实际 Brier 收益。死亡率 43 条照原样保留。按已知原预测和历史改动的相似性估计下一次是否值得查询，获得读数之后才允许按证据和修正方向决定保留。收益不为正允许放弃。只用了拟合期的收益训练动作，较新阶段只更新读数尺度及其预测映射。

```bash
bash run.sh value_readback.py fit body
bash run.sh value_readbid.py cal body
```

尚未用校准分数选取动作。标普直接提问的 154 条全部是 EDGAR 汇总量，没有公司业绩详情。日经的直接提问包含 Nikkei 225，返回的是 132 条 GRXEUR 和 22 条 XAUUSD。两种直接提问均有约 98% 平均概率落在相似或不适用这两类。在该段将所有直接提问的判读都转成修正，标普和日经的 Brier 收益总和分别为 −0.968 和 −2.315，按三训练种子均值净改错约 4.33 和 3.33 条。日经的替代提问得到 137 条回复，其余 17 条保留，收益总和 +0.200。纽约的三种目录提问都返回 KEWR 站点的同一种短时预报。多个提问既可能命中相同内容，也可能仅因为通用关键词而取回错误标的。不能把发出检索或文章相关当成得到目标事实。

后续遮蔽及同样本对照命令如下。原预测、上一轮自动方案、相同查询仅给标题来源和时间、同日期自动查询、取消拒绝、强制搜索、置换收益均保留。检索机会相同不保证可核验的底层来源数量相同。带 strict 的追加组在上一轮自动流程之后继续查一次，单独统计新增花费，不能归入纯单次检索组。替换成先前公告的组保留实际采纳位置，不能视为独立可部署对照。末段需另行冻结，以下命令仅用于训练期校准。

```bash
bash run.sh value_readback.py fit header
bash run.sh value_readbid.py cal header
bash run.sh value_readback.py cal body header
bash run.sh value_readstudy.py cal
```

### 针对当前预测错误的提问

在严格早于预测时刻的信息上，把原预测与外部测量分别排在自己的历史分布里，考虑它们相差多少。第一段学习方向与修正，第二段逐笔记录三种子下实际的改对、改错、概率损失和旧材料替换。只有额外概率收益和净改对均为正、优于上次发布、且在早期有足够支撑时，才纳入主要提问候选。这个筛选是探索性的，候选多、可用历史少，相关量有机会误入。对标题、测量名和时间范围分别设匹配条件，通过也只表示字段有匹配，无法保证新闻中已发生该事件。

提问前仅给常规概率、决策、摘要、类别差别和历史错配示例。问题与测量词可以重新撰写，也允许不查。旧反馈与当前材料隔离。主组应用当前相对位置，读后按修正方向检查旧收益，允许不采纳。没有历史分值的提问组也共享初筛目录和时间选择，故只检验把分值和失败范例交给 9B 的边际贡献。错配组只错开目录分值，移去失败示例。字段式读取器与上一节的文本阅读器不同。

```bash
bash run.sh value_crossings.py fit cal
bash run.sh value_pledge.py cal trained --inspect
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pledge.py cal trained --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pledge.py cal untrained --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pledge.py cal displaced --physical=0
bash run.sh value_mandate.py cal trained
bash run.sh value_underwrite.py cal
```

对照保留不查、同一问题改自动选词、同日同费和同一视图内的自动选择、所有可发起时点的强自动、历史中位或上一份替换、关闭保留。中位值替换可单独检验仅将极端预测往常见值修正能带来多少收益。匹配费用对照对齐了找到对应字段的时点和声明费用；搜索未命中、读取实际文章数及模型耗时需另计。历史拟合后共 417 个校准时点可以发起提问。预定使用全部 1,067 个时点计分，包含不搜和保留。

### 全量校准结果与失败原因

下表每项都使用相同的 1,067 个训练期校准时点，按七个任务等权、三个预测种子平均，百分制。固定常规指使用相同的既有常规预测和决策。追加提问组先付出既有自动检索的费用，再付提问费用。

|方式|宏 F1|AUROC|实际观察|
|---|---:|---:|---|
|固定常规|75.812|85.493|不开外部查询|
|学习检索并读正文|74.349|85.443|809 次查询，802 次取回，69 次读后保留，733 次施加修正|
|同样查询，只给标题、发布方和时间|74.905|85.467|遮蔽正文及其读数，保留检索位置|
|自动检索加同一阅读器|74.762|85.338|两组读后均允许保留|
|按预测缺口写出测量名和对象|76.038|85.540|417 次提案，394 次发出，207 次取得可用测量|
|同日同费自动选测量|76.041|85.532|只匹配可定位字段的既有时点和声明费用|
|历史中值替代实际测量|76.008|85.482|保留当期问题与读取位置|
|前轮强自动|77.242|86.229|含共同前置任务共 444 次查询|
|强自动后再提问|77.412|86.282|另付提问费用|
|强自动后提问，遮蔽实际读数|77.433|86.222|与上一行匹配动作位置|

读正文相对常规背景改对 5 条，改错 20 条。宏 F1 差 −1.463 个百分点，配对时间块 95% 区间 [−2.417, −0.644]。相对标题组 −0.557 [−1.368, 0.225]。测量式提问相对同日同费自动检索改对、改错各 6 条，差 −0.003 [−0.400, 0.434]。对照删除训练分数与反例时差 +0.061 [−0.213, 0.357]。强自动后再问相对原强自动 +0.170，经本次对照校正的区间 [−0.074, 0.515]。校正未覆盖此前全部探索，不能据此认定有提点。

测量式提问在 650 条上事前放弃。其余 417 次模型没有直接选择停止。23 次输出格式不合格，165 次对象或字段不符。能定位字段的 229 次中又有 22 次没有可用值。最终 207 次全是天气，纽约 45 次、旧金山 111 次、休斯敦 51 次。三个地点各自只有一种有效的提问，未能展现按当期需要改变提问的价值。

另外使用单线程 LightGBM，在原概率的对数上加受限修正。每个已训练的预测器都先复算拟合时的分数。默认稀疏特征合并导致不一致时关闭这一选项并重新核对，处理发生在校准评估前。全部文本、联合输入、联合输入扣除条件期望分别为 73.105%、73.283%、74.250%。该试验读取多项材料，仅用于判断是否存在显著的联合收益。

```bash
bash run.sh value_adjacent.py readstudy strict_agent routine strict strict_auto strict_header
bash run.sh value_adjacent.py underwrite strict_trained routine strict strict_automatic strict_masked
bash run.sh value_gradient.py fit cal
bash run.sh value_treestudy.py fit cal
```

### 根据未匹配的提问补充来源

9B 确实问到了标普盘中成交量相对二十日均值、日经半小时带方向的波动分位和联邦基金利率变动。将可对应的观测和间接代理分开。原行情档案派生的报价只能检验计算方式。SPY 是基金，不能直接冒充指数或日经。已补入 [SPY 五分钟交易记录](https://www.kaggle.com/datasets/bankoleoluwole/spy-y19-y24-5m)、[公开讨论](https://www.kaggle.com/datasets/bayillageda/stocktwits-sentiment-data) 与 [分周行情记录](https://www.kaggle.com/datasets/brtnsmth/intraday-market-data)。版本号、字节范围、原始校验和与处理参数保存在来源清单。正文、原始归档和账号数据不随代码发布。

交易清单中保留 56,204 条可用五分钟记录。与 [HistData 的时区说明](https://www.histdata.com/f-a-q/) 和 [纽约交易所常规时段](https://www.nyse.com/trade/hours-calendars) 一并核对，夏季与已有报价存在一小时错位。保留原始时钟，统一额外延后 60 分钟再留 10 分钟发布缓冲，每次只用完整、严格早于截止时点的窗口。讨论保留 2,741,944 条，按毫秒时间和纽约本地时间交叉验证，缓冲 15 分钟。自报看多 655,296 条，看空 536,879 条，其余未标注。回溯档案不能验证当时的删帖、编辑和收录偏差，不将未标注解释成中性。分周压缩成员按目录取回 101 份，经过去重的清单不代表连续无缺失。

```bash
bash run.sh value_public_tape.py transactions forums
bash run.sh value_tapetime.py
bash run.sh value_forumposts.py
bash run.sh value_barview.py
bash run.sh value_screens.py
```

### 新归档的时钟、正文索引和提问步骤

对每个可确定秒数的行情快照，按照纽约当地时区转换为 UTC。只用 2020 年同一标的重叠的五分钟变动，不读取预测答案。冬季和夏季在零偏移下的相关分别为 0.977 和 0.889，错开一小时都小于 0.06。两份周文件只有分钟时间且含同刻多条记录，全部排除。保存 206,247 个分钟快照，留 10 分钟缓冲，窗口末端固定在截止前 12 分钟，缺行不补。计算分位只允许用同标的、同窗长和更早的截止时点，至少 15、至多 60 条记录。不同窗口之间可能重叠。实际统计单位是预测样本。原有报价衍生的分位继续单列，不能算作新增信息源。

讨论正文去链接、账号引用和全体共有的基金代码。按 UTC 可用日对规范化后的内容去重，丢弃 84,093 条没有可检索词的记录以及 40,063 条重复项，保留 2,617,788 条。倒排表按可用时刻与稳定序号排序。检索只用此前 24 小时的匹配词，不使用全库词频或未来的相关性分数。每次至多返回最后 32 条命中的消息。消息中的立场是自报意见，命中词语不能证明一个事件确实发生。对于已发行的新闻和公报，按词面覆盖、文本密度和时效返回一份文档。只搜标题时连排序也不接触正文和正文长度。索引统计字数、文章数和帖子数，比较时需识别不同计费单位。

第一轮在 156 个离线提案中得到 25 个选题和 131 个停止。停止发生在准备候选库的阶段。第二轮为提案者提供更早的档案词汇、第一次的提案以及缺失原因，把提出假设和实际付费分成两个决策。9B 写了 156 个候选，重写时去重后共 91 个不同的提示。非实时报价不能被解读为实时指数，数量类提问只允许向明确的标的发起。交易基金的活动度不是整个指数的成交量。[大阪交易所日统计](https://www.jpx.co.jp/english/markets/statistics-derivatives/daily/index.html)通常次一营业日当地九时才更新，不能用来填补更早的日经盘中查询。

```bash
bash run.sh value_snaptime.py
bash run.sh value_baskets.py
bash run.sh value_streamtext.py
# 以下命令在确认物理卡 0 空闲且为 3090 后逐条启动
CUDA_VISIBLE_DEVICES=2 bash run.sh value_beats.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_beats.py language --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_briefing.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_briefing.py language --physical=0
bash run.sh value_topicviews.py fit cal
```

### 学习问题的价值，并排除不可能改变决策的查询

将问题看作一项有成本的观测。第二段拟合样本的前 2/5 用于建立第一次读数映射，之后每 16 个时点重新纳入已严格结算的历史。每条路径保留原预测、返回的标量、历史条件下的标准化读数、受限的类别修正、Brier 损失变化和是否纠错。公告使用关键词密度和词面覆盖度，讨论使用命中消息中自报立场的收缩均值，交易记录使用对应读数。对所有问题采用相同的估计和选择规则。词面命中不是事实核实与因果证据。错误的对象与不存在的数字不能变成当前观测。

提问前按常规预测的相似性对更早的收益加权。选择历史与局部概率收益都为正、不会净改错、可用历史达到要求的提案。先选题，再在原词和改写间选择。读后只考虑修正方向一致的历史，若支持或收益不足，保持原概率和类别。全局自动组使用同一题库挑选过去收益最高的一项。条件自动组逐题利用当期概率和该题的可反转范围，也可以不买。二者都能利用 9B 生成的词库，前轮强自动使用历史统计词而不调用该生成器。新配置先执行这一强自动步骤，再决定是否追加查询。普通组则从固定常规直接出发。

事前可以知道每个标量的经验秩上下界。去除已知背景的条件期望后，读数乘以固定的向量，再按最大绝对值同比缩放。所有非空读数的对数几率增量都在两个端点连成的线段上。分成 8 段，在每段内对类别分数的两两差取端点范围，逐项界定归一化指数函数的分母，得到每类概率上下界。若三种子在每段中原冠军的得分下界都严格超过其余类别上界，跳过该查询。缺失或读后拒绝本身就保留原类。此保证仅对当前单标量、已冻结估计器及固定滚动决策参数成立。跳过时概率可不同，AUROC 不保证不变。已对每笔潜在查询和实际返回分别核对，另有二类、三类、六类随机合成测试。

已有[决策一致概率研究](https://ijcai.org/proceedings/2013/372)和[主动获取特征综述](https://ijcai.org/proceedings/2026/860)。这里值得验证的具体贡献，是在事前根据**这个问题的读数范围和失误记录**推断全文检索是否有机会改变时间序列的滚动分类，利用已结算时点提供的反事实校验结果。不能笼统声称首次提出按需检索、停止查找、置信度门控或决策稳定性判定。

```bash
bash run.sh value_actionloss.py
bash run.sh value_purchasestudy.py cal
bash run.sh value_adjacent.py purchasestudy strict_agent routine strict strict_auto_service strict_auto_full strict_time strict_raw strict_rewritten
bash run.sh value_reachability.py cal strict routine calendar
bash run.sh value_gatesample.py cal
bash run.sh value_adjacent.py gatesample smart routine strict matched_service exact_numbers_reach prior_time train_topic train_words no_refusal
bash run.sh value_adjacent.py gatesample train_words plain_words train_topic plain_topic wide_train_words
bash run.sh value_adjacent.py gatesample wide_train_words wide_plain_words wide_train_topic wide_plain_topic
```

### 可复核的校准期差异

这轮校准已经反复使用。下列比较没有使用训练尾段、原验证、原测试答案。各组以相同 1,067 条为分母，含 42 条固定保留的负对照。问一次指一次逻辑查询。首步的统计词查询与第二步的全文或数值查询，底层开销不同。预算比较同时列出命中的实际读数，第二步在本轮被选中的材料为公告和讨论。每份公告或每条讨论计一条，篇幅、服务与计算成本不能相互等价。下表中后七行共用的前置流程包含初查 147 次、复查 57 次、预先公布的日历查询 44 次。前两行没有这 248 次查询。

|配置|宏 F1 %|AUROC %|追加前全部查询|追加查询|追加读数|
|---|---:|---:|---:|---:|---:|
|固定常规|75.812|85.493|0|0|0|
|固定常规后直接用新策略，不做范围筛除|75.887|85.492|0|1025|见查询账本|
|已冻结强自动|77.242|86.229|444|0|0|
|强自动后追加，允许拒绝但不筛范围|77.692|86.330|444|1025|8913|
|强自动后追加，执行搜前范围检查|77.692|86.348|444|165|2197|
|同日同服务，全局自动追加|77.124|86.292|444|165|2650|
|同日同服务，条件自动追加|77.280|86.255|444|165|2472|
|同题同取回位置，只用时间间隔|77.313|86.184|444|165|2197|
|禁止读后保留|77.705|86.348|444|165|2197|

- 追加查询 165 次，其中未命中 18 次，读后保留 44 次，103 次改变概率。相对 1,025 次，少付出 83.90% 的追加请求，最后两步合计从 1,221 降为 361，完整流程从 1,469 降为 609。分类逐种子完全相同。与原强自动完整流程的 444 次相比，仍多付出了 165 次。校验的是行动回放下的用量，离线穷举候选和训练成本另计。
- 相对固定常规 +1.880 个百分点，块长 8 的校正区间 [0.311, 3.790]。相对已冻结强自动 +0.449 [−0.187, 1.264]，三种子分别 +0.466、+0.182、+0.700，多数票改对 6、改错 5。相对同服务的全局自动 +0.567 [0.084, 1.190]，改对 7、改错 0。相对同服务条件自动 +0.412 [−0.038, 1.031]，改对 3、改错 0。每组试验内的校正不能覆盖多轮探索。
- 第二步在固定完整方案的 165 个日期上，按历史可用率和当期类别可能性选题，直接使用题名为 76.801%，一律改写为 76.837%。换成训练收益选题，分别为 77.628%、77.666%。固定改写规则时选题贡献 +0.830 [0.181, 1.596]，但跨服务取回内容和阅读成本不同。固定训练选题时一律改写贡献 +0.038 [−0.137, 0.248]。由策略逐次学习用哪个版本相对直接题名 +0.064。保留原预测相对强制使用所有返回 −0.013。均不能单独主张有确定增益。
- 同一题库中任何可能改变分类的题都可获得一次请求时，有 306 个可检索日期。用此较宽口径，训练选题提升仍为 +0.830，固定选题后改写 +0.071，后者区间仍跨零。由于方案是在训练期反复比较出来的，需与同预算的强自动和保留组进行冻结复核。

### 进一步压缩两步决策与匹配材料量

先把自动检索的六类有效回复与没有回复分别代入，只用较早历史和原预测计算各分支可能的第二个问题。第二步的读数是一个标量。给定历史，读数只通过经验秩影响预测，因此逐一检查历史上的不同取值和相邻取值之间的非空区间，另加没有回复。检查包括读后拒绝，接近浮点比较边界时保留请求。第二步不可能改变任何种子的硬分类时跳过。如果第一步所有分支都给出相同的硬分类，或剩下的是同一个问题且所有回复到分类的映射一致，也可以省去第一步。这个结论依赖固定的历史排序、阅读规则、分类映射及两步顺序。不能用于任意自由文本模型。

下表按原始请求明细逐时点合并。保留全部样本，先从固定背景自动初查、复查、查询日历，之后才执行这里研究的两步。因此 299 是末两步的请求量。全文讨论中的未命中也记作一次查询，完全未查要求所有步骤都没有发出查询。

|训练期校准 1,067 条|共用前置|自动查词|追加|全流程请求|全流程未查时点|宏 F1 %|AUROC %|
|---|---:|---:|---:|---:|---:|---:|---:|
|原强自动|248|196|0|444|799|77.242|86.229|
|同样压缩强自动|248|140|0|388|844|77.242|86.081|
|未压缩两步|248|196|1025|1469|42|77.692|86.330|
|只检查追加范围|248|196|165|609|755|77.692|86.348|
|只压缩追加步骤|248|196|138|582|757|77.692|86.323|
|联合检查两步|248|161|138|547|786|77.692|86.244|

联合检查的 161 次自动查词中 157 次命中，按原方案记录 1,667 个来源单位。第二步取得 57 份公报和 1,685 条短消息，120 次取回，92 次改变概率。72 个时点同时执行了这两步。逐种子分类与未压缩方案完全相同。最后两步少用 75.51% 的查询，完整流程少用 62.76%。相对同样压缩的强自动，完整流程多 159 次请求。回放只计算检索次数，不包括离线训练、建库、候选穷举。实测部署延迟和费用尚未验证。逐样本账本保存在运行目录下的 `open_evidence/mechanisms/workshop/compiled/end_to_end`。

再用固定的 165 个追加日期做归因，同时匹配日期、资料服务和每个日期实际送给读数模型的条数。每组用共同返回数的最小值。公共文件有任一方取不到时，双方都保留。论坛消息按可用时刻由近至远截断。这个诊断必须看到多种查询的结果，不能直接作为在线分配规则。165 次中 147 次有共同材料，其他 18 次保留，七项全部计分。四格对照均使用 66 份公报及 1,870 条消息。

|选题步骤|直接用题名|固定用 9B 改写|
|---|---:|---:|
|匹配服务后按历史可用率和当期类别选择|77.001|77.042|
|按已结算的真实收益训练选题|77.479|77.542|

选题主效应为两列差值的平均，+0.489 个百分点，三个因子对比的校正区间 [−0.059, 1.133]。改写主效应 +0.052 [−0.062, 0.185]，交互 +0.022 [−0.340, 0.463]。五个实际查询任务的选题点估计都为正，旧金山贡献最大。训练选题相对按可用性选题不能代表相对所有自动策略的增益。上述表格在不同的阅读量约束下计算，不能把 0.83 作为控制条数后的结果。

在同一批日期另做配对，每组 66 份公报、2,131 条消息时，完整选题与改写策略相对同量的条件自动追加检索为 +0.375 个百分点，八个直接比较的校正区间 [−0.074, 1.000]。多数票改对 3 条，改错 0 条，精确 McNemar p 为 0.25。校准期证据尚不足以认定自主检索稳定优于强自动。各组逐任务分数、时间块区间和逐种子结果见运行目录下的 `diagnosis/interval/invoice`。

```bash
bash run.sh value_decisiontree.py cal
bash run.sh value_flowbook.py cal
bash run.sh value_fullcost.py cal
bash run.sh value_invoice.py cal
bash run.sh value_factorials.py
```

### 让主动选题能读到真实的利率变化

`bash run.sh value_decisions.py` 将训练时间范围内的联储公开决议变成上下限与基点变化。保留原文位置、档案标识与可用时间。必须明确出现委员会的决定，不能把异议者偏好的数值当成多数决定。26 份同标题公告中 25 份有相应正文，一份操作指引不推断成新决定。5 次非零调整的最后一次是 2020 年 3 月 15 日。后续的训练反馈期没有可用的新利率变动，未将它追加成预测增益。使用 `test_fullcost_decisions.py` 验证同文异议、分数、严格时点与全部查询计费。

### 同时刻的不同目标与两面提案

训练期尾段生成无标签预测时，旧读取器要求此前的截止时刻严格递增。此前的纽约有 1 对、旧金山有 8 对相同截止时刻的记录，目标日期都不同。保留原有读取器和已签名输出，新入口 `value_simultaneous.py` 只用于尾段的 `transfer` 和 `locate` 两步，分别写入时钟审计与额外检索清单。要求标识唯一、同刻目标日期递增、所有资料严格早于各自截止时刻、所有学习标签在新阶段前结算。保持每份材料只计一次的规则。其余步骤仍用原入口。

为检查通用语义能否胜过简易词频，取错题反馈之前已经结算的历史预测，按原类别概率的平方根内积最大化做无放回配对。挑选结果不同、原预测相近的两天，比较同一发布者最近版本中出现的用词。社区消息用截止前一天最新最多 256 条挖掘历史术语，实际预测只允许一次最多 32 条。统计选词直接用差异排序的前五词。对 9B，分别给真实差异、位移后的差异、仅高频词。各方向可独立拒绝。改写时不提供方向和收益标签，只给原题、来源和历史高频词。搜索移除正反两侧共有的词，任一侧为空则不采购。不同词仍可能同义。用真实历史问答的预测收益另外学习不搜和搜后保留。单篇正文或消息组的两个词量相减。题目命中率、条数和直接收益需分开审计。

```bash
bash run.sh value_specimens.py
CUDA_VISIBLE_DEVICES=3 bash run.sh value_counterwords.py subject --physical=1
CUDA_VISIBLE_DEVICES=3 bash run.sh value_counterwords.py language --physical=1
bash run.sh value_twosided.py fit cal
bash run.sh value_teachviews.py
```

### 反向问题不能当作天然的反例

312 个提示位置提出 209 次选题、103 次停止。相同输入共用输出。改写阶段 134 条不同输入中 127 条格式有效、7 条失败。题目含义可能重复。例如同日询问美联储与央行的利率决定，并不能构成两个相反事实。只收录来自较早结算反馈的收益。重复使用的校准期结果如下。

|校准组|等权宏 F1 (%)|相对强自动，百分点|
|---|---:|---:|
|强自动|77.242|0.000|
|上一轮单主题自主追加|77.692|+0.449|
|双向选题只用题名|77.434|+0.192|
|双向选题和择词|76.889|−0.354|
|双向选题仅给频繁词|77.155|−0.088|
|双向选题用错位反馈|77.157|−0.085|
|直接统计选词后条件选择|76.666|−0.576|
|双向方案保持原动作，仅拒绝旧结果|77.046|−0.196|
|训练反馈也要求新发布|77.242|0.000|

原双向方案的 352 次询问中 44 次未命中、67 次拿到未用、241 次改变概率。标普 134 次返回只有 31 个不同版本。金融两项 191 次返回沿用了前一截止前的材料，156 次引起概率改变，多数票合计改对和改错各 3 次。这里的新发布指自上一个更早的预测时钟起首次可见。训练也只允许新材料后，询问降到 56 次，实际调整 29 次，预测分类与强自动相同。主方案保留之前的单主题搜索。不能把减少搜索的收益当作分类增益。

```bash
bash run.sh value_wordbids.py cal
bash run.sh value_adjacent.py wordbids agent routine strict common shifted literal conditional_count lexical_title delay
bash run.sh value_neweditions.py
bash run.sh value_freshbids.py cal
bash run.sh value_adjacent.py freshbids fresh_agent strict filter_agent old_agent fresh_conditional_count fresh_pooled_free
bash run.sh value_firmness.py
```

### 检查证据是否有可能扭转原预测

基于所有可控对数几率增量的矩形范围，固定当前决策截距和斜率。以各类概率的未归一化质量为变量，目标类得分不低于其余类可写成线性不等式。给目标类最大质量，再逐个求其他类质量的上限和总量约束是否可同时满足。平分算可能。测试包含与独立线性规划求解器的对照。只把所有其他类均压至最低会漏掉部分多分类可行解，该早期开发诊断已弃用。有效表名为 `open_evidence/confidence/pressure_polytope.csv`。

六项通过预检的任务中，较晚拟合段共有 1,062 个时点，三个种子共 778 次分类错误。每个类别的对数增量限于 ±ln(2) 时，至少 438 次无论材料为何都不能改对。相同限制下，在校准期的单主题自主方案上，535 次错误中至少 305 次无法再修正。此处的次数包含三个种子对同一目标的判断，不当作独立样本，不意味着其余错误可以被学会。

### 跨过分类边界需要多少外部信息

```bash
bash run.sh value_units.py
bash run.sh value_react.py cal
bash run.sh value_adjacent.py react ratio_agent strict old ratio_only_temperature ratio_auto_dates ratio_auto_service ratio_reuse pinned_original pinned_measured
```

用已结算记录拟合一个不增大原置信度的温度变换，按每次估计前的历史单独学习。在变换后的概率上重新学习外部信息的条件作用。检验把作用换回原对数几率尺度是否有益。若增量恰为零，动作保持原预测。否定结果也记入存档。

仅在变换后的概率上估计证据作用、保持原幅度，七项校准宏 F1 为 77.537%。转换到原尺度后为 77.126%，相对原方案 −0.566 个百分点，多对比校正区间 [−1.368, 0.096]。固定同一批 998 次查询、496 次采纳，保持原读数为 77.450%，换算后相对它下降 0.324 [−0.715, −0.013]。单独把强自动概率做温度变换、再用原决策器的对照为 71.969%。变换会扰乱原决策标尺，这个低分不能替代 77.242% 的强自动。

### 每份记录能否作为一个完整证据

```bash
bash run.sh value_pagefit.py fit cal
bash run.sh value_pageledger.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_reportcheck.py --physical=0
bash run.sh value_pagetrial.py cal
```

将同一发行、同一时间段内的观测量共同用于正则化多项逻辑更新，按以往资料的可用性对字段做条件化处理。过去记录不足、未能取回、没有采用时保持原输出。较晚拟合段每 32 个时点更新一次，只使用已结算的更早时间。冻结的读数模型在后续阶段不再学习。比较同一天用当前版本与较早版本、遮蔽和只改变温度。按旧决策推断、仅当具体证据推动类别改变、保留校准后类别未变的预测以及按原标尺放大四种方式全部记录。每个物理版本的总训练权重最多为 1。官方日历等同一版本中可能涵盖多条事实，计数偏保守。自动策略可选相同档案且同样学习事件贡献。有每个时点同请求数量、同原始收费单位的对照。收费单位可包括若干分钟的报价或多张图，不能当成统一的在线时延。

9B 做两次无得分的机制判断，正序和逆序各一次。只用字段定义、已知常规信息和预测目标。两次都未判不适用才准许检索。该机制只检验搜索前的语义约束，自身不代表生成新搜索词。

```bash
bash run.sh value_adjacent.py pagetrial log_relevant routine strict agent log_automatic log_same_payment log_pooled log_ignore_post log_carry
```

采用语义检查的完整记录读取法在 1,067 个校准目标上发出 669 个请求，19 次没有记录，265 次查后保留，385 次应用。宏 F1 为 77.104%，相对自动选整页增加 0.304 个百分点，多重校正区间 [−0.161, 0.735]。自动组获得相同请求日期与收费量后，分类差异为零，AUROC 差 −0.001 个百分点。相对已有强自动 77.242% 的差为 −0.139 [−0.695, 0.327]。这不足以证明语义判断带来增益。

### 从原判断无法纠正的错例追问外部资料

```bash
CUDA_VISIBLE_DEVICES=2 bash run.sh value_outreach.py --physical=0
bash run.sh value_corridor.py
bash run.sh value_specials.py
```

用已结算拟合记录对每个不同的原判断与备选结果组合，记录原判断错误和在原纠偏范围内不可达的次数。向同一 9B 分别提供无反馈、实际反馈、错位材料。问题覆盖直接预警、关联对象和独立发布，每项可自主停止。共 180 个位置、168 条不同提示。按反馈方向生成的词用于资料发现。各组共享新资料，发现一条来源不等于检索增益。必须另设同库对照。

9B 提及湾区 KOAK、KSJC 站点和周边能见度变化。为使同样的查询适用于所有地区，从 [IEM 机场观测站](https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS)补齐原始常规及特别报文。使用研究开始前有建档日期的地区站点，在 55 公里内取最近站点，在 55 至 160 和 160 至 310 公里内按八方位各取最近站点，合并原有机场清单。51 个站共 2,353,700 行原始记录，按来源散列在本机储存，不全是可用事件。站点元数据为今天能取得的回溯目录，不能保证历史地理坐标及覆盖无变化。获取器支持离线核对与按包续传，13 包完成后才发出清单。日期范围为 2012-10-01 至 2015-11-05 零时之前。

### 报文的有效时间及可检索性

```bash
bash run.sh value_weathercodes.py
bash run.sh value_settlements.py
bash run.sh value_vicinity.py
bash run.sh value_vicinity_read.py fit cal
```

直接解读 [METAR 报文](https://www.weather.gov/asos/METAR.html)，不读归档系统另算的天气值。每条核对站名和 UTC 日时分，排除 4,772 行事后重建、704 行更正或缺测标记、49 行时刻不符、2 行无法识别。2,348,173 行符合基本格式。只在每个预测时钟前 90 至 30 分钟取其中最新一条，右端不含，六小时前用不重叠的对应小时。逐站或同一方向汇总，变化只计算两个时刻都出现的站点。记录观测时刻、源文件及行号，未观测置缺。覆盖以研究前段为准。检索单位按预先申请的最大报文数计费。报文含观测时刻而无逐条到达时刻。另有延后两小时才允许使用的压力对照。

[东京金融交易所历史库](https://www.tfx.co.jp/en/historical/cfd/)有日经和道指的每日合约资料。[当时的交易时段说明](https://www.tfx.co.jp/publication/pdf/kaishya1910_e.pdf)表明夜盘可延续到下一个日本自然日，恰逢美国收盘附近。交易日按 UTC 零时加 30 小时才允许使用。延迟对照再推迟一天。1,908 行中 1,896 行符合价格和交易量条件。不同合约重叠时仅取当日可用合约中交易量最大的，用该合约自身的昨日结算值，不跨合约计算跳变。记录的延迟是一项假设。该来源和大阪交易所的合约有差异，不应算作对指定交易所的精确命中。历史数据库也未保证没有事后更正。

两类材料以同一索引呈现。对早期有足够覆盖的材料，在原时钟上增加纽约 56、旧金山 42、休斯敦 60、两项金融各 2 个可查条目。每一条目指明预期查阅的记录种类和数量。没有将站点和时间视为独立的实验样本。训练读数器与既有整页读数器共享时间顺序、正则化及条件变量。新旧两种延迟使用同一套系数和历史归一化。

### 从搜索词到可回答的问题

```bash
CUDA_VISIBLE_DEVICES=2 bash run.sh value_leadbank.py embed --physical=0
bash run.sh value_leadbank.py match
CUDA_VISIBLE_DEVICES=2 bash run.sh value_leadjudge.py --physical=0
```

基于历史档案字段说明，用词项和 Qwen3-Embedding-0.6B 余弦的倒数排名和检索。每个问题最多取三个不同发布者，词项无重合时不允许给目录顺序加分。644 条不同文本在同一个索引中，复用 26 条已有向量。包含原问题、原问题加备选类别，以及 9B 在三种反馈条件下生成的开放提问。预检只提供说明，不提供当前文章、观测值和命中标志。对每个候选交换标签次序进行两次判断，分直接、部分相关和无关。判断可能有误，特别是指定站点、交易所、表格类型或来源时，语义相似不能代表事实相同。机器判定和人工核对要区分。

### 新证据库同日期预算检查

```bash
bash run.sh value_leadpolicy.py fit
bash run.sh value_leadpolicy.py cal
bash run.sh value_adjacent.py leadpolicy asked routine strict agent auto paid blind displaced topic precise no_keep always masked previous delayed
```

保留三种原始决策，主比较从强自动开始，每个时点最多再查一条。搜索词只能由当时的原判断、备选类别与原拟合期已结算的经验驱动。对返回的条目在查看其当前内容、是否存在之前计算历史收益。同时考察概率损失、对数损失和净改判。查后按历史上同向修正是否值得来决定是否保留原判断。相同版本训练权重之和限制为一。自动追加也能学上述规则。同日预算组先锁定另一个策略的日期和收费单位，允许按自动收益取同价记录和放弃采纳。

| 七项训练期校准，1,067 个目标 | 宏 F1 % | AUROC % | 新增请求 | 未取回 | 取回未改概率 | 改概率 |
|---|---:|---:|---:|---:|---:|---:|
| 常规背景 | 75.812 | 85.493 | 0 | 0 | 0 | 0 |
| 原强自动 | 77.242 | 86.229 | 0 | 0 | 0 | 0 |
| 强自动后用错例提问 | 77.116 | 86.315 | 506 | 38 | 122 | 346 |
| 同日同收费自动追加 | 77.208 | 86.317 | 506 | 19 | 142 | 345 |
| 9B 无历史反馈 | 77.311 | 86.207 | 473 | 146 | 198 | 129 |
| 只用原问题 | 77.279 | 86.253 | 54 | 1 | 14 | 39 |
| 新材料额外延迟 | 77.262 | 86.302 | 506 | 38 | 122 | 346 |
| 同一行动屏蔽所有读数 | 77.242 | 86.229 | 506 | 38 | 468 | 0 |

新增请求没有包含已冻结的强自动开销。同日对齐的 506 个请求合计 1,145 个申报计费单位，未承诺实际返回记录量完全相同。遮蔽固定候选、文档时刻、命中和采用标志，只把读数的影响归零。延迟列只对新材料换用较早的值并固定采用标志，统计未取回沿用原取回清单，不能当成全流程延迟后的成功率。

主方案相对强自动 −0.126 个百分点，13 个比较校正的区间 [−0.534, 0.304]。多数票改对 1、改错 5，精确 McNemar p 为 0.21875。相对同日同价自动追加 −0.092 [−0.397, 0.000]。纽约新增的一组西向测站变化改对 1、改错 3。两项金融都没有出手。按拟合期的相同条件，标普 154 条目中 15 项有正收益且通过最低支持数，日经 154 条目中 16 项通过。真实反馈提问分别找到 11、9 个不同条目，与上述合格条目交集均为空。语义检查前后都没有合格交集。按 9B 两种顺序都认为有直接答复计，无反馈和实际反馈各有 26/60 个位置至少有一个候选。不能将返回相关材料当成有效提点。

### 用较早时段生成题目，再用较晚时段估计是否值得读

```bash
CUDA_VISIBLE_DEVICES=2 bash run.sh value_leadcourse.py raw --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_leadcourse.py rewrite --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_leadindex.py embed --physical=0
bash run.sh value_leadindex.py match
bash run.sh value_leadgrade.py cal
bash run.sh value_adjacent.py leadgrade full routine strict agent earlier catalog_rewrite feedback_raw no_context_rewrite wrong_link_rewrite paid automated masked commit force stable previous delayed
```

将预测模型的较晚拟合期再按时间划分两段。对每个原判断及备选类别，给出前一段结算后有收益和有害的档案例子，包含当前与滞后材料的概率损失差、改判得失、过往漏判和正确判断时证据的倾向。例子按固定种子置乱，使用真实数值、同目录不提供数值、同目录错配数值、不提供例子四种条件。前两者有相同的候选筛选，差值只表示显式提供历史结果的贡献。9B 分别针对支持改判和保留来提问。第二次调用仅见题目和主题，改写一次。题目可以离开所举例子或停止。160 条提问皆解析成功，改写 142 条不同提示。此版本没有训练 9B 的权重，学习发生在反馈提示、收益估计和行动上。

第二段只用前一段的提案，按原预测分布计算局部和全体收益，学习要不要查、是否采用同向改变。三地各 116 条用于提问，117 条用于查阅决策。两个市场分别为 76、77，流感阳性为 25、26。交界处未结算的样本不用于提问。原先的医疗死亡率负对照保留。整套流程先查较早历史，随后才在 1,067 条训练校准目标上评估。第一段缺少某次发行的情况不会由第二段同版补齐。步骤沿用已经多次检查的开发数据，结果仅用于比较机制。

| 显式反馈 | 原主题直接检索 | 再生成搜索词 |
|---|---:|---:|
| 仅给同一目录 | 77.154 | 77.154 |
| 给对应收益 | 77.108 | 77.069 |
| 错配收益 | 77.126 | 77.126 |
| 无目录 | 77.153 | 77.153 |

完整版本相对同目录但无收益提示 −0.085 个百分点，16 个对比的校正区间 [−0.630, 0.440]。改写相对直接使用反馈主题 −0.039 [−0.128, 0.000]。禁用查后保留时 76.808%，保留带来 +0.261 [−0.008, 0.656]。相比同日价格自动组 77.166% 为 −0.098 [−0.549, 0.250]。对强自动 77.242% 为 −0.174 [−0.732, 0.229]。该策略在 563 次请求中有明显的对象错配，包括问纳斯达克而获得 103 次原油记录，以及问流感而获得 23 次企业公告。即使日期合规，这些也不能计为查到了所需证据。该结果仅用于记录故障。

### 先核验问题和档案的对应关系

```bash
CUDA_VISIBLE_DEVICES=2 bash run.sh value_leadguard.py --physical=0
bash run.sh value_leadproof.py cal
bash run.sh value_adjacent.py leadproof agreed routine strict agent full automated paid masked feedback_raw catalog_rewrite wrong_link_rewrite previous delayed
```

冻结上述三条候选的目录，以同一 9B 交换标签顺序核验请求对象及时间约束。两次都直接匹配且至少有一个有意义的共享词或标识的才进入历史收益选择。旧方案 563 次请求中，409 次机器判为直接匹配，154 次对象错误，包括 103 次原油、23 次企业公告及 28 次把强对流展望配到地面观测。已实际请求中没有单列为时间错配的案例。这不等于所有时间都准确。机器判断仍可能将机场附近的整片雷达当作具体机场回波，将逐小时预报当作机场终端预报。

重新选择后请求 424 次，缺 2、取回保留 227、改变概率 195。宏 F1 为 77.126%，比未核验高 0.057 个百分点，12 项校正区间 [−0.107, 0.379]，多数票对错不变。与强自动及同日同费自动均差 −0.117 [−0.537, 0.208]，多数票改对 0、改错 2。叠加在已保存的 77.692% 自主预测后为 77.704%，增量仅 0.012 个百分点。纠正检索错误有审计价值，但不能据此声称精度改善。

### 检索外部信息后的滚动决策压力测试

```bash
bash run.sh value_rankscope.py
bash run.sh value_memoryscale.py
```

加载已冻结的状态读者和相同状态加外部字段的预测。训练侧保留观测到的最近 64 个更早分数，按严格早于当前的预测时刻更新，不读新标签。分别做经验分位映射、对数概率融合、概率增量、对数几率增量与相对排序变化。这个信息诊断开销较高，包含每个实际使用任务的多条记录，不代表单次自选搜索。

对相同概率，分离原有滚动标尺、只更新已分配的类别、同时更新已分配类别和概率三种解码历史。都按原来 64 个预测的窗口，原始预热分布一致。原方案冻结每个时点的历史决策系数，反馈两列则由各自先前发出的结果更新。新增压力测试不会替换预先指定的主比较。各方法自行更新时，相同概率的不同日期也可能受到历史改判的影响。负对照固定。表中均为七项训练期校准宏 F1 百分比。

| 输入 | 原固定标尺 | 更新类别历史 | 更新类别与概率 |
|---|---:|---:|---:|
| 未调整预测 | 72.899 | 72.899 | 72.899 |
| 固定常规 | 75.812 | 75.670 | 75.615 |
| 强自动 | 77.242 | 76.719 | 76.428 |
| 自主选题及改写 | 77.692 | 76.999 | 76.246 |
| 常规与状态读者等权 | 74.939 | 74.819 | 74.510 |
| 常规与含 16 个外部字段的读者等权 | 74.618 | 74.786 | 74.932 |
| 将 16 个外部字段给出的对数几率差乘 0.5 加到自主预测上 | 77.675 | 77.182 | 76.671 |

固定标尺下，两种等权读者间的平均 AUROC 变化为 +1.27 个百分点，宏 F1 变化为 −0.321 个百分点。两者都更新各自的类别与概率历史后，宏 F1 差值转为 +0.422 个百分点，仍低于常规。原有自主策略相对强自动从 +0.449 变成 −0.181 个百分点。仅把两者概率差或排序变化放大并不能建立稳定优势。表内比较尚未针对全部探索做校正。

### 当天的修正和过去的修正如何影响分类

```bash
bash run.sh value_carryover.py
bash run.sh value_reissue.py cal
bash run.sh value_stresspair.py
```

保留同一时点的强自动概率和实际追加结果，分别在固定分配参数、历史记录已发类别、历史记录已发类别与概率的三种口径下重放。三个历史状态均仅访问前 63 个记录。当前时点先计算不追加和追加的两种决策，完成检验后再更新各自历史。对照原精确积分计算、随机截断和已冻结的逐样本分类，均一致。对比对象一直是启用相同滚动规则的基线。没有修改计分规则。

按三个种子的预测记录合计，固定标尺下 42 次改判中有 27 次改对，15 次改错。完整滚动时共有 57 次改判，28 次改对，25 次改错，4 次从一个错误类别改到另一个错误类别。在当天已进入的相同历史上只开关追加证据，会有 48 次改判，改对和改错各 23 次。总差异中只有 11 次完全由先前历史造成，其中 5 次改对，3 次改错。分解量有互相抵消的情况，不能直接相加。这些记录包含同一个时点的多种子，不能当成独立样本。

|读后处理|固定标尺|只滚动已发类别|类别和概率均滚动|AUROC|每种子平均修改概率数|
|---|---:|---:|---:|---:|---:|
|固定常规|75.812|75.670|75.615|85.493|0|
|强自动|77.242|76.719|76.428|86.229|0|
|追加自主检索|77.692|76.999|76.246|86.330|611|
|任一历史有改判才采用|77.692|76.999|76.245|86.258|24.3|
|固定标尺有改判才采用|77.692|77.042|76.649|86.247|14|
|至少两种历史一致改变|77.583|76.977|76.541|86.244|14.3|
|全部历史一致改变|77.483|76.905|76.692|86.238|8.3|
|沿原方向最小幅度保留各自改判|77.692|76.999|76.245|86.242|24.3|
|等量自动，固定标尺有改判才采用|77.317|76.707|76.423|86.194|17.3|

以上为原有 1,067 条校准记录，不做独立验证解释。各组搜索次数保持不变。只在固定标尺有改判时写入，概率质量有损失。严格匹配同一日期、同一来源类型和相同阅读量的自主组与无约束自主组此时的概率和分类相同。相对等量自动，完整滚动高 0.225 个百分点，同步时间块 8、两种滚动合计十个比较的校正区间为 [0.000, 0.612]，多数决改对 2、改错 0，精确 p = 0.5。相对强自动高 0.221 [−0.313, 0.920]。改进了方向一致性，尚未获得可靠优势。对买回的同一份材料，是否允许改变概率和是否值得事前发起请求仍须分别检验。

## 分清取回不同材料和用不同规则读同一材料

```bash
bash run.sh value_exposure.py
bash run.sh value_samecopy.py fit cal
bash run.sh value_separation.py
bash run.sh value_commonread.py cal time literal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_samecopy.py fit cal --physical=0
bash run.sh value_commonread.py cal semantic learned force weak residual
```

在原等量消融上逐次核对材料。文章按文档和发布版本匹配，讨论按实际交付、截短后的完整有序编号序列匹配。直接对照中双方发出 165 次请求，各有 147 个时点获得材料，114 次收到完全相同的材料。33 个取回不同材料的时点中，32 个是标普、1 个是旧金山。三种子中至少一个改变分类的时点只有 8 个。纽约、休斯敦和日经的直接对照均不提供区分两种动作的证据。原样保留所有任务与全部 1,067 个样本。

旧读者针对不同搜索词分别从历史拟合。因此即使拿到同一篇报道，预测也可能不同。在固定标尺的同一批冻结分类上，分别先交换取回相同的部分和取回不同的部分。宏 F1 非线性，取两种顺序的平均贡献，两项相加严格等于总差。同步时间块重采样，区间按 10 个差值与 3 个分量作组内校正。下列为训练校准期，单位为百分点。

|比较|相同材料贡献|不同材料贡献|总差|不同材料贡献的校正区间|
|---|---:|---:|---:|---:|
|自主与等量条件自动|0.000|0.375|0.375|[−0.107, 1.087]|
|选题训练主效应|0.120|0.368|0.489|[−0.260, 1.205]|
|改写主效应|0.032|0.020|0.052|[−0.120, 0.192]|
|在训练选题下，逐次择词相对始终用原题|0.064|0.000|0.064|[0, 0]|
|在训练选题下，一律改写相对始终用原题|0.064|−0.026|0.038|[−0.208, 0.178]|

相同材料的贡献无法归因于找到新材料。不同材料部分仍可能夹带读法差异。逐次择词与始终用原题有 6 个日期返回不同材料，分类差异全部来自另 2 个获得相同材料的日期。因此过去不能从 +0.064 推断改写确实找到了更好的消息。

新读者固定输入。按拟合期时钟与种子为每个可选服务抽一个问题，未命中不补抽。校准期复用所有原定对照的材料，文章取标题和正文合并的前 2,304 字符，讨论按时间倒序连接取相同长度上限，去网址和账号。只读时间的对照使用单篇发布时间或讨论中最早一条可用时间。词项对照用任务文字的命中密度或讨论原有的公开立场。两种读者都在拟合时使用同一批查询，校准期追加自主与等量自动分别为 77.294 / 77.013 和 76.771 / 76.929。仅时效也能给出正差，须与正文表现一起检验。

9B 只看到截止时刻、目标、来源类别和摘录。看不到搜索词、取得材料的方法、立场字段或标签。交换两个方向的次序，用同一约束解码器独立判断，保留无明确方向选项。每份可见材料在相同任务和时钟上共用判断。按序用已结算样本学习有界的证据强度。自适应读者要通过拟合段的前向检查，模糊或不支持的改变均放弃。比较不做前向检查、固定强度、允许不一致证据与相对背景残差的版本。所有读者逐条校验相同输入必得相同概率，未读到证据必须精确保留原预测。去身份后的本地材料和归档均不进代码仓库。

### 固定读者并对照材料时钟

```bash
bash run.sh value_materialpair.py commonread_time commonread_literal
bash run.sh value_materialstatus.py cal
bash run.sh value_materialpair.py commonread_semantic commonread_learned
bash run.sh value_materialpair.py commonread_literal commonread_semantic commonread_learned --subtract body
```

只读时间时，自主相对等量自动 +0.282 个百分点，校正区间 [−0.114, 0.728]。任务词密度或公开立场的共同读法相对等量自动 −0.158 [−0.858, 0.459]。同一动作分别只看时间、看语义，比较两种读法下动作差值的变化，并在同一批时间块中同步重算。此差值表示相对时间线索的增量，改变了读者，不是保持正文处理方式不变的随机干预。

### 用实际返回的内容学习搜索反馈

```bash
bash run.sh value_copyspace.py collect fit cal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_copyspace.py embed fit cal --physical=0
bash run.sh value_copyspace.py check fit cal
bash run.sh value_corpusfit.py cal assigned mean
bash run.sh value_copyroll.py fit cal
bash run.sh value_distinct.py cal
```

首次校验时，拟合与校准两段离线回放分别有 7,620 和 7,669 个不同的文章版本或有序消息组，摘录文本分别有 6,906 和 6,994 个不同值。按原等量消融截短材料时使用另一份精确内容清单，不以未截短的表示替代。Qwen3-Embedding-0.6B 根据相同摘录提取向量，沿用 448 个词元上限。多个搜索词命中同一篇时只保留一个表示。原始材料和消息编号仅保存在私有缓存中。

先按每个较早时点、每种已开放服务做一次随机指派，另在离线阶段对同一时点所有不同返回的表示等权平均。一个时间点在学习中只占一个观测。用已知常规概率和日历条件预测表示的均值，剩余部分用于拟合带常规概率偏置的正则化分类器。只在训练矩阵行空间内求解，等价性用独立小矩阵直接拟合核对。预测时只使用实际买回的一项，不提供当时其它文章的平均值。

先在拟合段顺序回放，每 16 个预测点更新一次规则，只用首次出手前已经结算的记录。记录每个问题能否取回证据、读后变化、分类损益和概率损益。在同一来源类型内相对历史最强静态问题做配对，相同答案的损益差必须严格为零，区别同一答案的多种写法与不同答案的价值。选择可针对常规预测状态，保留不追加和读后不修改两项动作。正式执行前写出所有请求索引。所有候选的穷举检索只供离线学习及回放，不作低成本线上调用解释。匹配日期和来源未必匹配消息数，必须同时核对实际阅读量。

### 共享读者的结果与代价

同一读者在相同材料上作相同决定。原等量比较共 165 步，其中 18 步无共同返回，147 步有返回。下表全部使用同一份固定常规与强自动输出，样本总数 1,067。区间按每个读者内的配对比较数校正，不能覆盖整个研究的多轮探索。

|读后规则|自主宏 F1 (%)|等量自动 (%)|差值，百分点|组内校正区间|
|---|---:|---:|---:|---:|
|只用时效|77.294|77.013|+0.282|[−0.114, 0.728]|
|任务词或讨论立场|76.771|76.929|−0.158|[−0.858, 0.459]|
|9B 方向，通过前向检查才用|77.242|77.242|0.000|[0.000, 0.000]|
|9B 方向，按历史估强度|77.151|77.151|0.000|[0.000, 0.000]|
|9B 有方向就给固定强度|76.808|76.853|−0.045|未计算|
|统一文本向量，指派样本拟合，不额外拒绝|77.439|77.300|+0.139|[−0.309, 0.773]|
|统一文本向量，每个时点独立材料平均，不额外拒绝|77.353|77.430|−0.077|[−0.401, 0.236]|

拟合期指派问题获得 1,313 份材料，9B 交换顺序后一致且没有并列的方向判断只有 282 份，另有 8 份最高分并列。金融中的 615 份只有 3 份有明确方向。三分类中不明确与中间类共用一个选项，这不足以判定其完全不含预测信息。校准期所有配对共用 503 份材料，计 922 个不同输入，全部完成。自主对照组收到的 147 份中仅 35 份明确，使用历史斜率时改了 21 条概率、5 个时点的至少一个种子分类。加上前向检查后没有改变。用同一读者重新学习题目收益后，追加查询 877 次，843 次返回，307 次拒绝，536 次改变概率，16 个时点改变至少一个种子分类。宏 F1 为 77.125%，与相同问题库的静态最高分策略完全相同，低于不追加的 77.242%。该策略读 3,757 条，静态最高分策略读 2,806 条，两者仅查询次数相等。这轮不能支持自主搜索的独立提升。

### 让模型改进能从单篇材料核实的问题

```bash
bash run.sh value_factbrief.py
for step in question opposite rewrite
do
    bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_factstage.py "$step" --physical=0 || exit 1
done
bash run.sh value_factshelf.py locate fit cal
for step in initial repair final
do
    bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_oppose.py "$step" --physical=0 || exit 1
done
for stage in fit cal
do
    bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_factshelf.py embed "$stage" --physical=0 || exit 1
done
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_factbasis.py embed --physical=0
bash run.sh value_factbasis.py score
bash run.sh value_factpolicy.py cal
```

限制在拟合段首次计算前向收益时已结算的档案。针对每个符合预检的任务、服务与类别对其余类别的划分，取先前的困难样本。二分类取正类，其余类别有多种时逐一处理。对同一批短摘录分别隐藏标签、给真实标签及条件超额词、反转示例标签并移动统计词的标签。隐藏组看到的示例也经早期结果筛选，只能解释为隐藏显式反馈。所有组都可提出可观测条件、相反条件和检索词或放弃。机器写出的陈述用于找材料，不能作为新闻事实。48 个提问对应 38 个不同的句子，生成相反条件和搜索词时重复输入只算一次。

同一 9B 在不知道分组和结果时交换选项顺序复核两种说法是否真的矛盾。最初 39 组通过，4 组同义、1 组其他、4 组不稳定。余下 9 组只允许一次重写，其中有重复输入。重查后通过 43 组。这属于同一模型的一致性检查，不能视作人工验证。原历史索引先检索实际返回，再把共同可用的正反说法变成语义差向量。所有提问者共享同一套材料读法。对照保留原始对立句、不核验、只投影到有反馈或无标签问题、直接用文本向量、只用发布时效。先按历史成效决定追加与否、选题和采用哪一种措辞。返回后根据同类来源的历史同向改动判断是否保留，每个历史时点内的重复材料计一次。消息数量另记。时效对照读同一查询的年龄，未套用正文的读后拒绝，不能当成只遮掉若干词的干预。

### 尝试按照历史上实际采纳的动作学习查询价格

```bash
bash run.sh value_executed.py cal
bash run.sh value_adjacent.py executed_tested adaptive routine strict automatic same_service subject language without_refusal_in_training no_reject
```

在上轮 9B 核验问题后，原始收益训练把被拒绝的尝试当成可用。原策略在校准段追加 198 次查询，共返回 4,786 条，148 次金融查询进入读后拒绝，41 次调整均未改变分类。用同样的拒绝规则在拟合期每 16 个时点前向重放，拒绝的收益计零，保留其查询成本。新策略 214 次追加共返回 214 条，207 次拒绝，7 次改概率。训练段内部反复使用的 1,067 个校准样本上，宏 F1 为 77.189%，低于不追加的 77.242%，差 −0.053 个百分点，8 时段配对区间 [−0.241, 0.067]，组内校正 [−0.344, 0.101]。相对自动检索差 −0.040，组内校正 [−0.373, 0.268]。两项对照的多数表决均无改对或改错，宏 F1 按三次训练分别计算再平均。直接用文本向量也落后自动检索（77.279% 对 77.344%）。改善了读取量，未证明预测更准。

### 同一份预报用逐时还是全天结果学习

```bash
bash run.sh value_validity.py practice cal
bash run.sh value_windowreader.py practice cal
bash run.sh value_windowpolicy.py cal
bash run.sh value_windowtest.py cal
bash run.sh value_adjacent.py windowtest aligned coarse strict metadata
bash run.sh value_adjacent.py windowpolicy feedback strict best coarse no_stop hold masked
```

七项均使用已发行、可按时间键复原的材料。对含多个生效时段的材料，在严格早于每批起点的历史中，按预报对应的实际起止时刻恢复结果。目标滞后一天时，当天的预报可以按当天已结算的结果训练，但不能作为次日的直接预报。每个时段在发布机构与时隙之间平分总权重。每批 64 个时点，前五分之一仅建立历史。相同的树模型和特征使用两种监督。逐时标签和公布时段一一对应，粗粒度学习则在时段内重复全天标签。没有子时段的材料共用一次计算。历史预测去除常规概率和时钟能解释的部分后，计算有界增量，每 16 条前向更新一次。检索时复用之前 9B 的问题，评分前先将可见的历史收益与拟议查询存档。

- 反馈词和不看问句的自动规则在 1,067 个校准点均为 77.192%，相对固定常规背景高 1.381 个百分点，相对强自动前置结果低 0.050。277 次追加，257 次命中，113 次改概率，1 个时点改变至少一条分类。没有选到逐时预报。强制检索 1,025 次为 77.312%。另有只看发布时间、发布机构和标题标识的模型，保留同样的可用条件，改了 0 条分类。
- 另按样本 ID 和固定种子将每个有效的逐时窗口预先指派给一个发布站，658 个同日期同站点的查询，655 次命中。其余样本保持强自动。两组都不拦截时逐时 76.865%，全天 76.944%。差 −0.079 个百分点，8 时段配对区间 [−0.533, 0.372]，组内校正 [−0.633, 0.470]，多数票改对 9、改错 6，精确 p 为 0.607。相对强自动差 −0.377，校正 [−0.949, 0.199]。允许按方向拒绝后为 77.097% 和 77.225%。这些数值不能证明细分标签更好，也不能把没有触达被试材料的策略等值当成读数方法的对照。

### 为已有财经新闻核对来源和抓取时钟

```bash
bash run.sh value_newsprint.py
bash run.sh value_wireclock.py
```

六份源文件逐字节与原 9B 的 `public/press` 和 `event_policy7/extra` 中经 [另一镜像](https://huggingface.co/datasets/luckycat37/financial-news-dataset) 下载的文件相同。相对原库新增原文 **0 篇**。本次只提供独立的时钟筛查账本。旧库按三个时间最大值再留一小时，重叠内容仍按原库的可用时间读取，不能把另一个下载地址当作独立来源或提前使用。

原始数据来自 [Drinkall 等人的研究档案](https://github.com/FelixDrinkall/financial-news-dataset/tree/3d87f0a8140d6517619d56ad9014f7f6c68abdcb)，用其发布的 2017–2022 年文件。两步可加 `--offline`。只在本地保存文章和凭据。逐年验证原始字节长度及 Git 对象标识，另外登记文件散列。忽略原档的实体、情绪和行业等后处理标签。仅收录完整原文栏非空且清洗后至少 280 字符的正文。该条件不能保证上游抓取完全无截断。依档案说明按 UTC 解读发布时间，抓取时刻要求带显式时区。所有查询要求发布不晚于抓取，若有修订时刻则不得晚于抓取。抓取后再留 15 分钟，严格早于决定时刻，正文距原发布时间最多 72 小时。对同一网址、重复正文只考虑最早可查版本，不能靠其后的版本改写过去。

六份文件共 46,163 行。去掉日期范围外 20,791、抓取过晚已失效 259、时间矛盾 24、缺正文或不合要求 13、没有及时预测窗口 1,036、重复 8,554，剩 15,486 篇可核对的真实网页正文。两个金融任务共用时钟，拟合时各 243/383 个时点有候选，校准各 139/148。每个时点的候选数中位数分别为 1 和 54.5，不可把档案密度变化视为预测规律。流感阳性率拟合 70/128、校准 30/51。死亡率负对照不参与筛选。三项天气的年代早于这批新闻，不能拿后期材料回填。另查 [IEM 的 BUFKIT 档案](https://mesonet.agron.iastate.edu/archive/)，试查没有取回目标年份所需的剖面，未计入可用材料。

### 补充可在美国收盘前观察的区域指标

```bash
bash run.sh value_euroclose.py
bash run.sh value_regional.py
bash run.sh value_regionalfit.py
bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
CUDA_VISIBLE_DEVICES=2 bash run.sh value_jurors.py --physical=0
```

从发布方公开页面读取 [欧元区波动率](https://stoxx.com/index/v2tx/)、[德国波动率](https://stoxx.com/index/v1x/)、[欧元区大盘](https://stoxx.com/index/sx5e/)、[欧元区银行](https://stoxx.com/index/sx7e/) 和 [欧洲 600](https://stoxx.com/index/sxxp/)。[VSTOXX 的发布历史](https://stoxx.com/vstoxx-turns-20-experts-appraise-the-volatility-indexs-standing-in-equity-markets/)和 [VDAX 编制说明](https://www.stoxx.com/document/News/2019/October/Guide%20to%20the%20VDAX%20Volatility%20Indices_l_3_2_e_DE_20191003.pdf)显示主指数已在 2005 年开始实时发布。封存 2011 年起到最后一个训练决策前的 14,078 个交易日数值及散列。原始网页只保存在本地。可用 `--offline` 核对。上游重新修订图表会改变散列。

页面标示中欧时间收盘。图表零时键只代表交易日期。统一等到交易日 19 UTC 才允许使用，并加做整日延迟。日期键不能证明具体历史版本的准确发布时间。常规时钟的两项金融校准各有 740 个可能的指标日期，722 个当日、13 个较早时点和 5 个缺失。目录同时包含以前的预报和文字公报，保留原时钟。所有任务接受相同的搜索机制，可申请任意目录。一次请求对应一份记录的一项读数。变动量另需既有序列端点。每种读数分别学习它能否改变某一类别相对其余类别的赔率，其余类的比例保持不变。

按较早 60% 形成第一次提问，中间 20% 供改写，最后 20% 独立于两次提问生成过程、供选择与定价。这三段只在原训练期的拟合部分内。只计已经结算的历史。用同一 9B 对 72 份目录描述分别交换直接、相关与无关的选项顺序。严格一致才允许进入硬筛选。纽约、旧金山、休斯敦分别通过 5、4、4 个来源，流感阳性率 1 个。两项金融各 10 个无关、1 个不一致，没有一个通过。单一硬门会漏掉重要候选，不能把阻断后的相同分数解释为读数方法之间没有差别。

### 查到什么和预测改变了多少

```bash
for phase in first adapt
do
    for part in topic phrase
    do
        bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
        CUDA_VISIBLE_DEVICES=2 bash run.sh value_editor.py "$phase" "$part" --physical=0 || exit 1
    done
    bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_regionindex.py "$phase" embed --physical=0 || exit 1
    bash run.sh value_regionindex.py "$phase" resolve || exit 1
done
bash run.sh value_offerdesk.py cal
bash run.sh value_fieldtrace.py cal
bash run.sh value_adjacent.py offerdesk evolved routine strict pooled conditional same_days same_source metadata first blind placebo topic phrase no_refusal no_stop delayed older_only
```

每个任务、每个可能的结果，分别让 9B 解释漏报和挑战误报。给真实反馈、隐藏收益、置换收益三个版本。第二次可以看第一次提案实际查到的目标、可用次数、概率损失净收益和净改对数，再修改选题和搜索词。生成过程中不读取校准标签。置换控制保留总体事件数，打乱字段归属。隐藏收益组仍看得到过往目录和第一轮自己的提案。第二次选题得到 63 次提议、20 次主动放弃、1 次格式失败。第一轮是真实反馈的 28 个题位中，原主题和搜索词都能检索但对应不同字段的有 13 个，第二轮有 10 个。检索通过字段文本与问题的语义及词项重合决定，第一名也可能错配。

读数只允许改变指定类别相对其他类别的赔率。搜前用提问结束后的历史同时核查全局收益与相似原预测下的收益。无正收益可以不查，收到不支持的修正方向可以保留。执行一次申请最多返回一条字段，绝对变化按单一历史序列计算，原有公开文件的正文仍按原始版本封存。原题和改写不一致时，可分别对同一时点、同一类别、同一目的定向替换。另列自动选择字段和固定常规背景。相同返回和相同类别时，代码断言预测保持相同。

|训练期校准策略|宏 F1 %|AUROC %|追加申请|
|---|---:|---:|---:|
|固定常规背景|75.812|85.493|0|
|强自动检索|77.242|86.229|0|
|上轮开放检索参照|77.692|86.330|1,025|
|强自动后追加自进化提案|77.250|86.247|198|
|相同日期自动追加|76.901|86.007|198|
|同日期同来源自动追加|77.235|86.281|198|
|第二次提案前|77.250|86.247|157|
|只用改写词|77.242|86.229|58|
|只看来源与发布时间|77.176|86.232|198|
|不允许不查|77.381|86.277|1,025|
|不允许读后拒绝|77.116|86.249|198|

1,067 个时点中 869 次不查，11 次未命中，101 次命中后保留，86 次改概率。只有 3 个时点改变至少一条训练种子的分类。标普查了 17 次欧洲波动率，无一通过方向复核。新数据延后一天后主分数仍为 77.250%。日经 131 次命中只涉及 21 份公告，61 次改变概率。全部分类变化来自日本央行材料中普通词的计数。固定相同题位将主题换成搜索词时，日经有 130 次双方都命中但材料发生变化。换词后取回其他资产变化量，不能将其作为目标指数盘中报价。

对强自动净差 +0.007 个百分点，块长 8 配对区间 [−0.084, 0.131]，16 个组内对照校正 [−0.129, 0.220]，多数票改对 0 改错 0。对同日自动差 +0.349，校正 [−0.144, 1.116]。同日同来源后仅 +0.014，校正 [−0.409, 0.508]。对隐藏收益版本低 0.047。不能用这轮结果支持自主选题更好。用于分解的其他版本保留在 `trials/offerdesk/cal`，实际动作、去重发行数和回退见 `open_evidence/regional/desk/orders/traces/cal`。这些均为重复校准诊断。

### 从找得到转到向提问者确认

```bash
# 两条 9B 判别和下方提问确认均需先检查物理 0 号 3090 空闲，再映射为逻辑 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_attest.py entailment --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_attest.py observation --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_ratify.py --physical=0
bash run.sh value_releaseaudit.py cal
bash run.sh value_sizing.py
bash run.sh value_redeem.py cal
```

第一步保留旧查询。由同一模型判断候选是否真的能回答该问题，以及这个字段在看见读数前是否有具体意义。分别轮转三个选项，以至少两票一致作判定。只检查名称、量纲、对象及测量定义。不能把词频当成文中数字，也不能把不同市场的指标视作同一个量。589 对问题和字段中仅 18 对被判为直接回答。在第二轮真实反馈的 42 个有命中的提案中没有一个符合这条要求。

第二步让原提问者知道返回了哪三项测量，只能明确选其中一项或放弃。即使同意，也只能称为模型接受了可用的近似量。省略发行方、改动字段、额外陈述等都不代为纠正。逐项保留原提案、第一次检索、模型确认、是否付费和实际采用的区别。两步都禁止提前读取当前观测值。

每期发行对训练收益的权重至多为一。在早段拟合单字段的有界赔率变化，在中段的逐时向前预测上分别学习对上调或下调采信的比例。设完全采信时概率由 p 变为 q，布里尔损失下降 g，采信比例为 u。只使用已结算结果，按 u·g + u·(1−u)·‖q−p‖²/2 计算部分采信的收益，在 [0, 1] 内取最大值。独立份数不足 12 时不采信。在后段才用这些比例评估查询的长期收益和相似时点收益。两者均为正才付费。各任务用相同规则。评分前写入整份动作表。另列无方向差异、完整采信、按日计权、相同期数和同日同来源等对照。只开时间的组用发行年龄代替内容并重估其作用，零更新组直接保留强自动预测。压缩版尝试两个方向的最大允许响应，均无法改变分类时不查，单独记录概率指标。

本节只做训练期机制诊断，供比较的校准期已重复使用。不得由局部通过反推独立验证结论。

原义核验组在 1,067 个校准时点全部放弃，宏 F1 仍为 77.242%。允许提问者确认后，在两轮问题及不同对照合计 336 个位置中，92 次同意、5 次无效、190 次停止、49 次不需要确认。第二轮真实反馈 56 个位置中只确认了 11 项，其中 5 次更换了排序第一的字段。两个旧金山问雾的检索最后接受了降雨指标，尚不能把模型确认当成语义一致的证明。

```bash
bash run.sh value_adjacent.py redeem confirmed routine strict strict_agent conditional pooled same_days same_source unconfirmed first blind placebo topic phrase no_refusal no_stop metadata zero delayed
```

第二轮确认后的校准宏 F1 为 77.368%，AUROC 为 86.279%，改对 1、改错 3。相对强自动 +0.126 个百分点，配对 8 时段区间 [−0.126, 0.384]，18 个组内对照校正后 [−0.262, 0.524]，精确 p 为 0.625。对同日同来源自动 +0.189，校正 [−0.183, 0.623]。无训练反馈提问为 77.434%。176 次查询有 1 次未命中，其余均有非零修正。压缩到 48 次追加查询后，三条种子的全部分类都一样，布里尔分数有差异。不能宣称自进化带来精度提升。

### 逐字检索、失败反馈与再提问

```bash
bash run.sh value_concordance.py
bash run.sh value_cuebook.py
# 所有 9B 步骤启动前先核实物理 0 空闲、可见设备为 RTX 3090
for stage in first adapt
do
    for form in topic wording
    do
        bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
        CUDA_VISIBLE_DEVICES=2 bash run.sh value_phraseplan.py "$stage" "$form" --physical=0 || exit 1
    done
    bash run.sh value_spanindex.py "$stage" || exit 1
    if [ "$stage" = first ]; then bash run.sh value_spantutor.py || exit 1; fi
done
```

在现有公开材料中核对 45,749 个正文版本、45,683 份不同文本。这里只重建逐字位置，未计作新增文章。材料发布与可用时间沿用上游校验。保留公告中与预测对象和时间对应的部分。同一决策只计一次相同正文。只匹配规范化后相邻的完整单词，不能跨句号和段间空行匹配。能查到的材料范围按每个决策时点重新计算。未来新增词不影响早期候选。

在拟合部分再按时间划段。最早段的两个连续时期分别考察正文词组的出现是否与原预测误差有关，只给出在两个时期方向相同的提示。三个提问组得到真实反馈、平移标签的反馈、无标签的常见表达。允许忽略提示自由提出不超过四词的主题、增加至多三种写法，或停止。另附同一统计量排序得出的自动词组。一次搜索只返回最新的匹配片段所在版本号、发布时间，以及检索服务按过去 24 小时指数衰减计算的匹配占比。并未让预测器反复阅读全部文档，需单列索引处理量。补充词与主题通过同一查询取并集，二次请求重复用旧索引。

在中间段给 9B 反馈命中量、独立发行数、方向失配、误差变化及同一措辞被用于其他问题的次数。收益只按已结算的日期算。相同材料重复出现时总权重至多为一。第一轮真实提示下 28 个提问位置的原题有 8 个在该段命中，扩写后为 9 个。分别有 5、7 个达到 12 份不同发行。标普六个位置均提出同一个降息短语。此处计数包括重复查询和提出后未被采用的查询，不能作为部署的实际搜索次数。

### 同等材料下，保护原判断与纠正原判断

```bash
bash run.sh value_spanprice.py
bash run.sh value_spanpolicy.py cal
bash run.sh value_adjacent.py spanpolicy evolved routine strict strict_agent confirmed automatic combined blind placebo previous topic wording no_stop no_refusal unsigned title recency hidden late
bash run.sh value_forkaudit.py
```

逐字检索第二轮的 84 个提问位置产生 80 个可用主题和 4 个格式失败，80 个扩词机会中有 1 个格式无效。检索表复用第一轮 160 条短语，新增 44 条。真实反馈组 28 个位置中，原题 27 项可解析，合并后有 25 种措辞。标普原先重复的 6 个问题改为 5 种提法。最后的训练段上 11 个位置能找到正文，4 个位置有至少 12 份独立文本，只有 2 个方向的原题和 1 个扩词动作通过收益核验。第一轮在同段均未通过。校准发起 227 次，195 次未命中，32 次改变概率。七项平均宏 F1 为 77.213%。对强自动 −0.029 个百分点，区间 [−0.177, 0.117]，18 个对照校正 [−0.265, 0.233]，多数票改对 1、改错 2。对盲提问 −0.131，校正 [−0.724, 0.319]。与按统计量选词的方案均决定查询的时点为零。两组查询时间不同，统计量方案的 77.032% 不构成同日等量对照。严格改成标题索引后没有一次命中。延后组只在原窗口内保留早于整天的资料，不能代表从全档案重建旧索引。

对早期同日、同服务、同实际交付量的 `invoice` 结果单独追踪。对每个种子，按自主组有无离开强自动原有分类分组，在固定的全部样本上分别替换两组分类，平均两种替换顺序，得到能相加的宏 F1 贡献。这是对已有判断的事后分解，不可用来按答案选查询。

|比较|保持强自动类别的贡献|改变强自动类别的贡献|总差，百分点|
|---|---:|---:|---:|
|自主与等量条件自动|+0.329|+0.046|+0.375|
|学习选题主效应|+0.198|+0.291|+0.489|
|自主改写主效应|+0.075|−0.023|+0.052|

多数票的 3 次直接胜出均在标普，强自动原先全部正确，等量自动追加后改错。三种子间的单独判断有差异，所以按种子平均后，保持原分类的贡献小于全部差值。两项选题和改写效应的组内校正区间为 [−0.242, 1.450] 与 [−0.108, 0.248]，校正覆盖本分解 10 组比较各 5 项指标。与早先只校正少数比较的区间不同。分解材料在 `diagnosis/retention`。实验因训练校准复用，只能用来寻找机制弱点。

### 搜索之前判断能否改变当前类别

```bash
bash run.sh value_classvalue.py
bash run.sh value_classveto.py
```

只用早于校准的拟合历史。从 641 个有反馈的预测时点中，135 个至少有一个查询会改变某个种子的对错。按本次读数中对数优势提高最多的类别划分回答，用已结束时点的真实误差减去命中同一请求时的平均误差。在相同的原预测上，计算各个可能回答对滚动分类分数的帮助。只把能改变类别的回答计入预期决策收益。不买的收益为零。

按 16 个时点一批向前回放，先留 12 个记录。直接用这条收益挑查询，569 个预测中多数票改对 14、改错 21。改为只审查原来要改变的类别，原版 10 对 4 错，要求额外历史净收益支持后 7 对 3 错。拦截损失更多正确判断。两种做法到此停止，未再用校准期尝试筛选阈值。留存每批起点和历史最迟结束时刻。

### 只从真实付费结果继续学习

```bash
bash run.sh value_paidstudy.py cal
bash run.sh value_adjacent.py paidstudy live routine strict smart conditional popular same_service no_topic no_generation choice critic no_stop no_veto continuous settled words literal recency earlier hidden
bash run.sh value_adjacent.py paidstudy critic routine strict smart conditional numbers_reach pooled_reach live settled
bash run.sh value_paidstudy.py review
```

复用原来 9B 提出的自由主题与写法以及已冻结的所有回答。匹配原有强自动检索的逐条初始概率。每 16 个时点更新一次，同一时钟不拆开。上一批真实请求中只有结果严格早于当前批起点的记录才可进入训练。没查询时不对任何动作记账。每一条已购买的材料，在收到真实结果后，训练其相对维持原预测的布里尔收益和对错变化。曾被拒绝的资料可作为已获得但未采用的反事实，另列只对实际采用结果记收益的对照。完整档案用于离线回放，策略更新不会将未查询的材料加入训练。预检覆盖同一时钟、付费项外的值全部损坏时反馈不变、未结算样本隔离和零修改精确回退。

校准段允许按时间顺序更新，尾段只用校准结束前已结算的记录冻结状态。尾段命令只生成预测，没有评分。各组与训练期固定常规背景和强自动共享相同的最初结构，表中统计的是额外行动。原策略仅在回答有可能改变类别时执行查询。

|训练校准段 1,067 条|宏 F1 %|AUROC %|追加查询|无返回|有返回未修改|改概率|
|---|---:|---:|---:|---:|---:|---:|
|固定常规背景|75.812|85.493|0|0|0|0|
|强自动|77.242|86.229|0|0|0|0|
|原自主方案，冻结|77.692|86.348|165|18|44|103|
|同时更新选题与采纳|77.583|86.309|168|29|57|82|
|只更新选题和措辞的价值|77.561|86.324|168|29|46|93|
|只更新读后采纳判断|77.714|86.333|165|18|56|91|
|读后收益只计实际采用|77.609|86.376|178|27|49|102|
|同样持续学习的条件自动|77.386|86.185|212|32|81|99|
|强制同日同类服务的自动方法|77.422|86.280|168|29|56|83|
|去掉训练选题，按出现率与不确定性提问|77.107|86.220|15|0|1|14|
|去掉词语改写候选|77.487|86.308|172|29|60|83|
|保持查询并隐藏读数|77.242|86.229|168|29|139|0|

主方案同时更新，相对强自动 +0.341 个百分点，8 时段配对区间 [−0.103, 0.874]，19 个对照校正 [−0.303, 1.220]，多数票 6 对 5 错，精确 p 为 1。对固定常规背景 +1.772，校正 [0.079, 3.815]。相对去掉改写 +0.096，校正 [0, 0.395]。相对去掉训练选题 +0.476，校正 [−0.210, 1.347]。两者均有请求日期和用量差异。即使同日同服务，两组额外交付数也有 2,078 和 2,188 的区别，不能据此单独归因。

只更新采纳属于看过上述对比后的补充分析。比原冻结方案高 0.022 个百分点，校正 [−0.103, 0.179]。只有两个时点的个别种子分类改变，多数结果完全相同。其三种子宏 F1 为 77.390%、78.459%、77.292%，相对强自动 +0.471，8 组补充对照校正 [−0.169, 1.270]。不能用其相对较弱的其他自动对照的正区间宣称达到主要目标。动作和时间见 `observed_history`，各任务指标、时间块和种子明细见 `diagnosis/interval/paidstudy_live`、`diagnosis/interval/paidstudy_critic`。

### 保持搜索机会不变，替换谁提题和谁写词

```bash
bash run.sh value_linguist.py
# 先使用 ready_gpu.sh 核验物理 0 空闲并确认为 RTX 3090
CUDA_VISIBLE_DEVICES=2 bash run.sh value_authorship.py concept --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_authorship.py expand --physical=0
bash run.sh value_authorship.py assemble
bash run.sh value_lexfetch.py fit
bash run.sh value_lexprice.py
bash run.sh value_lexfetch.py cal
bash run.sh value_lexbid.py cal
bash run.sh value_lexeffect.py
```

前轮同日期的 147 次实际返回中，114 次连查询都一样。允许自动方法使用 9B 的词库只能检验如何调度这个词库。为单独检验写作，先用严格早于第一批收益记录的已结算资料，按原概率相似性将目标类别和其他类别无放回配对。用组间词频差、共现和多样性选出统计主题和相关词。两边的服务、目标类别、主题数与原词长度沿用原方案，所以不能称统计组完全不依赖模型。14 个数字查询槽共享，130 个文本槽两组原题各 472 个词。统计主题加相关词与 9B 主题加 9B 改写各 508 个词。9B 提题复用原输出。参考历史差异词再向 9B 提问，留下 45 个，放弃 85 个。新检索只追加 411 列，重复查询使用原始缓存。

自由调用时，统计原题直搜 76.790%，统计原题与相关词二选一 76.069%，统计原题与 9B 改写二选一 76.525%。9B 原题直搜 77.564%，与相关词二选一 76.741%，与 9B 改写二选一 77.692%。相对强自动仍为 +0.449 个百分点，27 个直接对比校正后区间 [−0.259, 1.383]，多数票 6 对 5 错，精确 p 为 1。相对 9B 原题直搜 +0.128 [0, 0.456]。只用参考差异词后的新题 76.879%。新旧提案竞争 77.811%，额外查询 186 次，实际交付 77 篇、2,131 条讨论和 189 条行情。与旧提案相比 +0.119 [−0.044, 0.408]，不能单独归因于新题。

每套固定行动的四格比较，分别按各时点共同可读的最小条数重读最新前缀。有一组零返回时所有组回退。这是匹配后的条件诊断，不代表线上能事先知道可用数量。列中数值为 1,067 条全体校准样本七项等权宏 F1 %。

|按哪一组的日期查询|共同用量|统计主题和对照措辞|统计主题和 9B 措辞|9B 主题和对照措辞|9B 主题和 9B 措辞|
|---|---|---:|---:|---:|---:|
|9B 组 165 次，对照为相关词|21 篇和 896 条讨论|76.363|76.829|76.858|77.340|
|统计组 270 次，对照为相关词|71 篇和 1,240 条讨论|76.043|76.964|76.527|77.296|
|9B 组 165 次，对照为原题|32 篇和 1,022 条讨论|76.858|76.800|77.281|77.376|

以相关词作对照，以上两套行动的提题主效应分别为 +0.503 和 +0.408，改写主效应为 +0.474 和 +0.845。9 个对比校正后只有统计组日期的改写效应区间 [0.114, 1.721] 排除零。将相关词换为原题直搜，提题为 +0.500 [−0.340, 1.661]，改写仅 +0.018 [−0.126, 0.173]。统计扩词自身可能有害。这里改写是允许按历史反馈在两个版本中选择，不能推断每次强制改写都有益。交互作用均未排除零。对应数据在 `lexical_control/analysis`、`lexical_control/bids/cal` 与 `trials/lexbid/cal`。

### 换了查询到底改变了什么

```bash
bash run.sh value_lexorigin.py
```

逐一核对每份公告编号、讨论交付序列和行情项目。以替换两组预测的两种先后次序计算宏 F1 贡献，保留每个样本和种子的分类。按取回材料、是否改变强自动类别、是否额外调用分别做分解，三种分法之间不能相加。详见 `lexical_control/origin`。

新旧题竞争相对原题的 0.119 个百分点中，已有请求上的替换贡献 +0.132，新请求 −0.013。按材料分解，换了返回材料的部分贡献 +0.075，同份材料 +0.044。多数票改对三次都来自纽约。把 gfs nam 换为 gfs nam rain 时，2015-01-05、2015-03-20 换了公告，2015-01-27 仍用原公告。新增行情未修复多数票。直接用原题当改写对照时，选题的 +0.500 中 +0.475 来自收到不同材料的那些时点，按是否改变强自动类别分解却只有 +0.114 来自改变类别的时点。换到不同材料不能说明有新增事实得到核实。

### 在相同机会下直接学习给旧问题补哪个词

```bash
bash run.sh value_amend.py collect
bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
CUDA_VISIBLE_DEVICES=2 bash run.sh value_amend.py write --physical=0
bash run.sh value_amend.py assemble
bash run.sh value_amendindex.py fit
bash run.sh value_amendindex.py price
bash run.sh value_amendindex.py cal
bash run.sh value_amendbid.py cal
bash run.sh value_family.py amendbid direct feedback,routine,strict,root,no_feedback,rotated,residual,neighbor,question,switch,joint,with_model_bank,force_feedback,rank_feedback switch,root,strict joint,root,strict force_feedback,force_no_feedback,force_rotated,force_question,root left_root,right_root left_no_feedback,right_no_feedback left_rotated,right_rotated left_residual,right_residual left_question,right_question left_neighbor,right_neighbor left_switch,right_switch left_joint,right_joint
```

先找更早时期里含有原词的记录。剔除原概率和主题强度可解释的词频后，检查其余词与预测误差的关联。将这种线索、残差沿时间循环错位后的线索或无线索分别给同一个 9B。只允许新增一个词或放弃。另设直接提取预测问题中的高关联词、历史共现词、误差相关词三组控制。127 个可修改的原查询共 381 个模型提示。真实线索 115 个有效修改、9 个重复词和 3 个格式失败。错位组 113、4、10，无提示组 118、0、9。重复或失败沿用原词。三组未明确回复停止。

相同的 165 次机会，按目标类别、历史概率和时钟保持原先决策。只有新词在整体和相似预测中相对原词改善概率损失、未净增加误判、支持数足够且当前仍可影响决策时才接受修改。未命中、拒绝及未搜索样本仍计入。两段各回放 647 列新的历史查询，重复列复用，按 16 个时点向前估计后续收益。没有追加 9B 预测。另核对直接替换、按原排序替换、按同等交付量截短，以及上轮两套主题仅在原查询日竞争的结果。

|校准段 1,067 条|替换次数|宏 F1 %|AUROC %|实际公告和讨论条数|
|---|---:|---:|---:|---:|
|沿用原题与已选的写法|0|77.692|86.348|66 和 2,131|
|基于历史误差补词|7|77.692|86.348|66 和 2,131|
|误差错位|7|77.692|86.348|66 和 2,131|
|不给误差|0|77.692|86.348|66 和 2,131|
|机械使用误差相关词|8|77.474|86.333|66 和 2,131|
|机械使用共现词|38|77.480|86.323|66 和 2,131|
|机械补预测问题中的词|7|77.703|86.342|66 和 2,131|
|真实反馈后直接替换|165|77.275|86.301|79 和 2,534|
|限定在原有机会让两套主题竞争|13|77.823|86.332|67 和 2,131|

真实误差与错位误差虽然对应 105 条不同提案，但最终只有相同的 7 条标普更换，所有分类与概率和原预测方案完全相同。选题竞争在 165 次原有请求上只替换了 13 次，三种子 77.456%、78.453%、77.560%，均值 77.823% ± 0.548。相对原策略 +0.132，改对 3、改错 0，精确 p 为 0.25。截成相同条数后只剩 +0.087，2 对 0 错。相对强自动 +0.581，8 时段区间 [0.090, 1.159]，29 项校正 [−0.177, 1.572]，9 对 5 错，p 约 0.424。此处强自动在所有方法之前已经执行，需区分自动初查与额外行动，且上述校正不覆盖历次方案筛选。所有比较见 `diagnosis/contrast/amendbid/direct` 和 `amendment/bids/cal`。

### 对实际返回的片段做独立于预测结果的相关性检查

```bash
bash run.sh value_bearing.py prepare cal
bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
CUDA_VISIBLE_DEVICES=2 bash run.sh value_bearing.py read cal --physical=0
bash run.sh value_bearingcheck.py cal
bash run.sh value_family.py bearingcheck gates paired_relevant,routine,strict,conditional_relevant,root_relevant free_relevant,strict,paired_relevant paired_direct,routine,strict,conditional_direct,root_direct free_direct,strict,paired_direct paired_full,routine,strict,conditional_full,root_full free_full,strict,paired_full paired_general,routine,strict,conditional_general,root_general free_general,strict,paired_general paired_relevant,paired_direct,paired_full,paired_general paired_rejected,strict free_relevant,free_full free_direct,free_full
```

取每次真实交付最先出现检索词的相关上下文，公告按覆盖度挑片段后恢复原文顺序，讨论按时间从新到旧，最多 1,750 个字符。给同一 9B 预测问题、截止时刻、最新发行时刻、来源、搜索词与摘录，隐藏原预测、分组和答案。三个选项轮换，每个选项在每个位置各出现一次。若有并列则该次不算通过。严格组要求三次均认为有具体证据，宽组允许认为是相关背景，但不能有无关、并列或漏判。对资料的判断不能独立核实事实。相同片段不重复推理。读完再拒绝仍计费。

截成每组 66 篇公告和 2,131 条讨论时，新旧题竞争 147 次交付中，51 次一致判为直接、47 次一致认为是背景、19 次在两类相关判断间变化、6 次一致认为无关、6 次其他分歧、18 次有并列。旧金山查天气按 effect 命中联储声明的一次被一致判为无关。193 份不同输入对应 579 个判断。所有样本保留，三组均请求 165 次。未加核验时新旧题竞争 77.779%，同量条件自动 77.317%，改对 5、改错 0。宽组 77.578% 对 77.330%，4 对 0 错。严格组 77.442% 对 77.338%，2 对 0 错。对应三个差值与组内校正区间分别为 +0.462 [−0.056, 1.202]、+0.248 [−0.125, 0.944]、+0.104 [0, 0.359]。完整差值不能全算到直接相关材料上。

### 对有更新版本的资料先选版次还是先按词打分

```bash
bash run.sh value_liveissue.py fit cal
bash run.sh value_livebid.py cal
bash run.sh value_family.py livebid effect agent_current,routine,strict,agent_as_issued,agent_held,agent_keep_reader,automatic_current,writer_current agent_keep_reader,agent_as_issued,agent_held agent_held,strict,agent_as_issued agent_fixed,automatic_fixed,writer_fixed,strict retrained,routine,strict,agent_current,current_auto,current_statistical,current_writer,agent_as_issued current_auto,strict automatic_current,strict
bash run.sh value_livepair.py assemble cal
bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
CUDA_VISIBLE_DEVICES=2 bash run.sh value_livepair.py review cal --physical=0
bash run.sh value_livecheck.py cal
bash run.sh value_family.py livecheck support autonomous_even,routine,strict,statistical_even,original_even,autonomous_earlier autonomous_open,routine,strict,statistical_open,autonomous_even autonomous_even_topic,routine,strict,statistical_even_topic,original_even_topic,autonomous_earlier_topic autonomous_open_topic,routine,strict,statistical_open_topic,autonomous_even_topic autonomous_even_direct,routine,strict,statistical_even_direct,original_even_direct,autonomous_earlier_direct autonomous_open_direct,routine,strict,statistical_open_direct,autonomous_even_direct autonomous_even,autonomous_even_direct,autonomous_even_topic autonomous_open,autonomous_open_direct,autonomous_open_topic
```

最后几条命令里的 `review cal` 只核对校准组原文相关性。按[气象局关于区域预报讨论的说明](https://forecast.weather.gov/glossary.php?word=afd)和[更新规范](https://www.weather.gov/media/directives/010_pdfs_archived/pd01005003e.pdf)，更新时可能保留旧讨论。在本实验中仅把连续发布产品按同一机构和产品类型归为一组。对历史上每个截止时间只能用已可见的版本。同刻的并列版本全部保留。独立新闻、发言和单次事件报告仍分开索引。后续发布不一定否定早先所有论据，因此这是比较两种信息获取方式的消融。排序函数保持不变。原最高分仍可见时直接复用。

原 165 次查询中 30 次返回的连续公告已有更新，20 次另有命中，10 次无返回。纽约的 5 次多数票改错中 3 次用了旧版，同地 5 次改对中也有 2 次用了旧版。只在当时的索引中选择各组最新发布，不利用截止以后的更正记录。单纯拒绝有更新的回复为 77.766%，重新在新版档案估计阅读参数为 77.615%，重新估计选题和阅读参数为 77.435%。固定原选题、查询时点和阅读参数，只改变查找版本的组为 77.981%，相对原来 +0.158，5 对 2 错，校正 [−0.483, 0.760]。这是探索中表现较好的一组，更新全部学习步骤时该优势没有保住。

|保留旧阅读参数，165 次|自主宏 F1 %|条件自动宏 F1 %|差值，百分点|同时校正区间|多数票改对 / 改错|
|---|---:|---:|---:|---|---:|
|自然交付|77.981|77.411|+0.571|[−0.055, 1.377]|7 / 1|
|自然交付，宽组|77.945|77.649|+0.297|[−0.196, 0.875]|6 / 1|
|相同实际条数|77.845|77.447|+0.397|[−0.173, 1.163]|5 / 1|
|相同实际条数，宽组|77.809|77.625|+0.184|[−0.263, 0.886]|4 / 1|
|相同实际条数，严格组|77.507|77.446|+0.061|[−0.206, 0.340]|2 / 1|

自然交付自主 57 篇和 2,131 条，条件自动 53 篇和 2,406 条。相同条数两边都是 53 篇和 2,131 条，134 次交付。另 31 个时点仍计入。与原题对照同等交付时，新增选题只高 0.022，校正 [−0.250, 0.316]。同条数下新旧索引相差 −0.011，校正 [−0.605, 0.549]。相比不追加的强自动，自然交付 +0.739 [−0.026, 1.697]，同条数 +0.602 [−0.132, 1.547]。宽组自然交付 +0.703 [−0.016, 1.641]，多数票 10 对 2 错，精确 p 为 0.03857，仍未满足整体标准。相关性审查复用 176 份记录，另有 47 份，对相同可见提示去重后追加 123 个判断。明细见 `editions/matched`、`diagnosis/contrast/livecheck/support`。

### 正文的命中情况与时间、标题、来源

```bash
bash run.sh value_bylineseq.py
bash run.sh value_contentscope.py cal
bash run.sh value_family.py contentscope masks autonomous_open_body,autonomous_open_time,autonomous_open_metadata,autonomous_open_unique,autonomous_open_joint autonomous_open_joint,autonomous_open_metadata,strict autonomous_open_unique,strict autonomous_even_body,autonomous_even_time,autonomous_even_metadata,autonomous_even_unique,autonomous_even_joint autonomous_even_joint,autonomous_even_metadata,strict autonomous_even_unique,strict statistical_even_body,statistical_even_time,statistical_even_metadata,statistical_even_unique,statistical_even_joint statistical_even_joint,statistical_even_metadata,strict statistical_even_unique,strict autonomous_even_unique,statistical_even_unique autonomous_even_metadata,statistical_even_metadata autonomous_even_joint,statistical_even_joint autonomous_even_body,statistical_even_body autonomous_open_body,strict,routine
```

固定实际返回、命中时点、数量、定位字段与原检索顺序，分别改动读者能看的内容。元数据可以用标题命中强度、历史上最常出现的四个发布者的指示量、首末发布时间间隔与返回量。正文读数是命中词的频率和覆盖，论坛则是命中发言者自报的立场。这里不能把它解释为对所有材料的完整语义理解。校准前的旧索引用于学习读数与收益，本轮截止时刻按新版索引阅读。遮蔽对照使用原先依赖正文完成的检索，所以仅隔离检索后的读数。

在自然交付下仅按正文量读为 77.981%，仅看元数据为 76.999%，差 +0.983 个百分点，组内同时校正 [0.233, 1.857]，多数票改对 15、改错 4，精确 p 为 0.0192。用历史回归剔除与元数据共变的部分后为 77.877%，相对不追加的强自动 +0.635 [−0.045, 1.417]。相同材料量下正文读数对元数据 +0.846 [0.126, 1.695]，13 对 4 错。但在同一个多变量读者里加入正文仅 +0.277 [−0.522, 1.013]，7 对 4 错。剔除共变后的读数比等量自动 +0.452 [−0.058, 1.147]，6 对 1 错。不同读者的比较含学习方式差异，还不能独立证明自主选题。见 `diagnosis/contrast/contentscope/masks`。

### 在同一条材料里强制包含某个必要词

```bash
bash run.sh value_demands.py prepare
bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
CUDA_VISIBLE_DEVICES=2 bash run.sh value_demands.py write --physical=0
bash run.sh value_demands.py assemble
bash run.sh value_requireindex.py fit
bash run.sh value_needprice.py
bash run.sh value_requireindex.py cal
bash run.sh value_needbid.py cal
bash run.sh value_family.py needbid primary bound_rewards,routine,strict,original,degrees,bound_shifted,bound_exposure,bound_blind,bound_specific,bound_popular,bound_tracked,demand_rewards demand_rewards,original,strict,demand_shifted,demand_exposure,demand_blind,demand_specific,demand_popular,demand_tracked l0,r0 l1,r1 l2,r2 l3,r3 l4,r4 l5,r5 l6,r6 l7,r7
```

在拟合前段用已经结算的预测误差与词的出现量给模型反馈。要求在同一文档中满足一个自主提出的必要词，并至少命中原来一词。模型也可以放弃。这能检验多个词分散出现时，收紧搜索是否改变取回的事实。原题决定读数，避免换词时一起改变阅读标准。模型的四种提示覆盖 113 个有历史支持的问题，另有罕见词、常见词和残差关联词对照。真反馈得到 55 个词，58 次放弃，0 次格式错误。旋转反馈为 57、56、0，两者 97 个选择相同。只给频次时 2 次格式错误，不给提示时 17 次。复用已有命中后，每段新增 295 列检索记录。

对 309 对原题和收紧后问题逐批核对。只用此前成熟的拟合记录，保留超过不搜和原题、且没有净增加误判的动作，再对当前预测附近的历史做相同核验。51 对能通过全局条件。固定 165 次追加机会后，真正替换 13 次，仅 1 次改变概率与分类。该次由命中变成没有返回。宏 F1 从 77.981% 到 77.935%，差 −0.046 [−0.243, 0.000]，0 对 1 错。等量截断后两组分类相同。若直接按模型意愿收紧或放弃，仅发出 132 次，得 77.561%，差 −0.420 [−1.350, 0.182]，1 对 6 错。两种执行方式的真反馈与旋转反馈分类都相同。后者的等量比较只对齐收到的数量，查询次数可以不同。见 `required_words/bids/cal/complete.csv` 和 `diagnosis/contrast/needbid/primary`。全部为反复使用的训练期校准，未按尾段选条件。

### 让模型提出同一查询下能区分两种情况的线索

```bash
bash run.sh value_underlay.py fit cal
bash run.sh value_crosscue.py prepare
bash ../event_replay7/ready_gpu.sh 0 2 || exit 1
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crosscue.py write --physical=0
bash run.sh value_crosscue.py assemble
bash run.sh value_cuefacts.py fit
bash run.sh value_cueprice.py
bash run.sh value_cuefacts.py cal
bash run.sh value_cuejudge.py cal
bash run.sh value_family.py cuejudge forecast original_earned_errors,strict,routine,original,original_earned_rotated,original_earned_common,original_earned_unprompted,original_earned_score,original_earned_same_width,pooled_earned_errors,original_extra_errors original_extra_errors,original,original_extra_rotated,original_extra_score,pooled_extra_errors original_evidence_errors,strict,original,original_evidence_score,original_evidence_same_width,pooled_evidence_errors original_refuse_errors,strict,original,original_refuse_score
bash run.sh value_cuedeal.py cal
bash run.sh value_family.py cuedeal cues written_errors,strict,routine,original,pooled,written_rotated,written_common,written_unprompted,written_score,statistical_errors,statistical_score,both_errors,price_written_errors price_written_errors,strict,routine,original,pooled,price_written_rotated,price_written_score,price_statistical_score,price_both_errors matched_written_errors,matched_original,matched_pooled,matched_written_rotated,matched_written_score,matched_statistical_score both_errors,strict,original,both_score
```

在原 165 次追加机会里，纽约的 8 次相对不追加强自动的多数票改判全部发生在无雨日，6 次改对、2 次改错。日经两次改对与条件自动相同。仅凭命中多个词，无法说明检索得到了新的判断依据。因此保持原来的资料、服务和排序，先试验在命中资料中区分哪种情况出现。

按原始编号和时刻还原拟合与校准各自的 216,310、184,966 条去重讨论。每一题的候选词仅根据最早一段该题已结算的查询响应生成。按原预测、文档数量或字数以及原来使用的读数，去掉词语出现中可预期的部分。再计算剩余量与两种类别预测误差差值的历史关联。与移位反馈、只看频次、无提示和统计选词比较。模型可自己写词、给出两组相反的线索或放弃。历史选题范围继承拟合全段筛选，拟合中的重放仅用于训练。

共 111 个有支持的问题，444 条新提示。真实误差组 102 题通过严格解析，9 题格式不合。移位反馈 104 题通过、7 题不合。词频提示 92 通过、4 放弃、15 不合。无提示 87 通过、4 放弃、20 不合。对于有效提案，令 a 和 b 为两边每词平均出现次数。讨论中同一词在一条发言里只计一次。读数为 (a−b)/(1+a+b)，没有命中或两边相同时为零。只有训练期支持所述方向才允许改变赔率，不能把说反了的情况悄悄翻转。按每 16 条以前已成熟的历史，测量在已有读数之外再加入线索的概率损失和分类收益。对照包括只看线索、遇到方向相反就放弃原修正、始终加入以及按历史回报决定是否加入。保留旧预测和不搜始终为两个可取值为零的动作。

在 165 个时点中 138 次收到材料，46 次两边词数有差别，38 次方向有拟合支持。直接加入线索宏 F1 为 77.462%，相对原读数 −0.519 个百分点，组内同时校正 [−1.536, 0.239]，多数票改对 2、改错 12，精确 p 为 0.01294。只看线索 76.853%，拒绝冲突 77.867%。在拟合阶段有 28 题符合追加收益条件，实际下单记录中没有同时通过局部收益检验又触发的修正，故严格组完全保留原来的 77.981%。不把这解释为提点。

再把要求提前到查询前，优先选择有通过训练检验的具体线索、且整体胜过不搜的问题。强制同服务和同出手时机，不足时回到原题。实际换题 74 次，收到 141 份响应，改变概率 56 次，至少一个种子的分类改变 16 次。宏 F1 为 77.647%，比原选题 −0.334 [−0.974, 0.171]，比打乱反馈 −0.384 [−1.016, 0.130]，比统计选题加统计线索 +0.886 [−0.351, 2.506]。进一步加入线索读数为 77.607%。在六个组逐日截成相同数量后，每组 2,135 条材料，只替换题目相对原组 −0.122 [−0.415, 0.156]，相对统计组 +0.908 [−0.108, 2.387]。只能说明改变读者和选题有时会损害原方案。全部 1,067 条均计入，结果来自多次使用的校准期。记录在 `continuation` 及 `diagnosis/contrast/{cuejudge,cuedeal}`。

### 补充有成交时钟的风险证据

先前的问题涉及波动变化和跨市场消息，但讨论中提到波动的次数与真实价格变动不同。补充一个可按时段查询的测量工具。其目录由研究者接入，后续由同一决策程序决定是否需要、问什么以及是否采用。资料本身的收益与自主选题的收益要分开。仅作研究用途。

```bash
bash run.sh value_crossmarket.py pilot peer options
# 若获取目录正常但对象下载中断，可用独立连接从缺失分片续传。参数仅列尚未完成的标的。
# bash run.sh value_objectread.py SPY2020 SPY2021 SPY2022
bash run.sh value_marketclock.py all
bash run.sh value_fundindex.py
bash run.sh value_dailychain.py 2019 2020 2021 2022
bash run.sh value_pairprints.py
```

来自 [Syncster 历史分钟档案的固定版本](https://huggingface.co/datasets/syncster-data/historical-market-data/tree/eff0dac55d843b3b83caec819efa213021a3e3e5)。原文件在本地按目录长度和 SHA-256 核验。首条命令支持 `--offline`。成分股和市值分组不参与筛选。原始文件跨年，读取行情和合约时按 UTC 成交时间过滤，始于 2019 年，限于最后一个训练决策前。实际计算只使用该次截止前已完成的记录，不按合约到期日确定成交日。

- [EWJ](https://www.ishares.com/us/products/239665/ISHARES-MSCI-JAPAN-ETF) 与 [DXJ](https://www.wisdomtree.com/us/products/equity/dxj) 是不同组合，一个有日元风险，另一个采用汇率对冲，不能当作日经现货。[VIXY](https://www.proshares.com/our-etfs/strategic/vixy) 与 [VXX](https://www.sec.gov/Archives/edgar/data/312070/000095010322016370/dp180988_424b2-vxxvxz.htm) 属于短期波动率期货相关产品，不能当作 VIX 现货。按发行记录，VXX 本次只用 2019 年 5 月 2 日及以后的时段。档案中的 VIX 现货分钟记录不覆盖本研究期。
- 用另外一份交易快照，在 2020 年及以前的匹配时点对齐五分钟价格变化。固定比较正负一小时、五分钟、一分钟和零偏移。SPY 冬令时和夏令时的相关系数在零偏移均最高，分别为 0.967 和 0.891。HYG 和 TLT 同样以零偏移最高。保留 13 个标的 3,718,441 条有效分钟线。预留成交分钟本身和发布 15 分钟，构造的窗口在决策时点前 20 分钟结束。半日市按原来的决策时钟截断。区间价格只在同一天内比较。第三方历史档案可能含拆分调整或事后修订，时钟交叉检查无法验证每条记录的首次发布。
- [合约单位与行权说明](https://www.theocc.com/clearance-and-settlement/clearing/etf-options)和[周度到期说明](https://cdn.cboe.com/resources/release_notes/2018/Monday-Expiring-Weekly-Options-in-SPY.pdf)仅用于核对字段。按实际到期日选距当时 1 至 8 个自然日的 SPY 合约，排除同日到期、无成交、缺现货和同分钟同合约重复记录。680 个可对齐时点的交易时段内，20,569,068 条合约分钟记录中 17,922,140 条位于现价附近且通过数值检查。看涨与看跌要求同分钟、同到期日、同行权价，且行权价与现货之差在现货的 0.5% 以内，共 1,958,293 对。每分钟先取到期最早的，再选最接近平值的。跨年 10 日合并相邻到期年，不能重复计算比率。最终有 249,670 个分钟具备价格对，679 个时点在末五分钟有记录。两边末笔成交未必同时发生，不能解释为可执行的组合报价。成交量也不能确定交易方向或开平仓。
- 归档在 `public_markets` 下。全部统计为资料覆盖和时钟核查，不是对分类效果的检验。没有读取训练期末段和原验证、原测试答案。

### 按历史回报筛选可查事实及两次拒绝

```bash
bash run.sh value_pricedesk.py
bash run.sh value_wager.py
bash run.sh value_briefdesk.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_briefdesk.py subject --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_briefdesk.py rewrite --physical=0
bash run.sh value_briefdesk.py summary
bash run.sh value_marketlink.py
bash run.sh value_measurement.py cal
bash run.sh value_waiter.py cal
bash run.sh value_family.py waiter balance event_rewards_choose,routine,strict,event,event_same,event_identified,event_hidden,event_forced,event_rewards_subject,event_rewards_rewrite,event_machine,event_omitted_choose,event_shifted_choose,event_untrained_choose,event_listed,event_extension,event_rank event_machine,event_previous,event_extension,event_global,event_listed strict_rewards_choose,strict,routine,strict_machine,strict_listed,strict_extension
```

七项共用带发布日期、对象、字段、回看或前瞻区间与聚合统计的查询接口。金融市场的两组时钟各能额外接入 279 个候选字段。所有候选只要实时时钟不重合，就没有当时的读数。新增部分含 13 种资产的 6 类读数及 SPY 的 5 类期权配对统计。不同窗口、统计量和同一材料的多个摘要高度相关。候选数不能当作独立事件数。不能把这些交易数据称为新闻正文。底层文件在本机归档，只提交代码。

1. 在最早一段留出四成用于起步。以后每 16 个时点重新估计每个字段在常规背景外的修正，要求训练结果严格早于本批预测时间。以半平方概率损失的下降和改对减改错为收益，区分训练前后两段。每个增量从历史秩变换和给定原概率的残差中估计，限制单类对数偏移幅度为 ln 2。后段还未发生的收益绝不能进入首次选题。
2. 先给出决策中可能混淆的两个类别，允许 9B 自拟选题和放弃。另一步把选题改写为检索式。真实分数、移位分数、隐藏分数和不含反馈的候选都是同一模型。共 60 个情境，四组共 230 条去重的选题提示和 106 条改写提示。真实组 17 次停止，43 次提出问题，选题和改写分别有 34、33 次词面命中。这个命中包含错误，例如“降水概率”可能误取条件降雪概率，不能当作正确寻址。
3. 结清第二段后检查两段的支持度、收益和当前预测相似度。下单只看旧轨迹与当前预测。预先排除在已知读数范围内无法改变类别的动作。取到读数之后，再单独检查方向是否在历史上获益。没有合格动作就不搜。拿到读数仍然可以拒绝修改。延迟对照必须退到严格更早的时钟，遇到多个目标共享同一发布时间要整体跳过。
4. 训练期校准 1,067 项的 `event` 是已含正文和讨论的历史方案。所有费用、改动数均是其上新增部分。固定背景 75.812%，原强自动 77.242%，原事件方案 77.981%。首次真实选择没有一项同时通过前后两段检查，新增请求 0，增益严格为 0。同日期自动组也没有请求。自动在全库选择则下单 297 次，5 次没有回执，191 次收到后不改，101 次改变概率，宏 F1 76.794%。多数票对原事件方案改对 1、改错 14。仅选新增市场数据下单 59 次，宏 F1 77.255%。少搜的收益不能解释为搜到了有用事实。
5. 每个任务的四项基础指标和 AUROC、配对时间块区间、七项等权平均、精确 McNemar 及回退见 `diagnosis/contrast/waiter/balance`、`trials/waiter/cal` 与 `witness/receipts/cal`。按块长 8 同时校正的自主组减全库自动为 +1.187 个百分点 [−0.110, 2.693]。仍需与保留原预测及同样查询费用的对照比较。校准段反复用于开发，局部区间没有覆盖跨轮选择。

### 失败原因能否帮助再选题

```bash
bash run.sh value_reconsiderseq.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_reconsiderseq.py write --physical=0
bash run.sh value_reconsiderseq.py match
bash run.sh value_renewseq.py orders cal
bash run.sh value_renewseq.py pay cal
bash run.sh value_family.py renewseq charge event_repair,event,strict,routine,event_blank,event_misprice,event_fresh,event_pooled,event_wrong_pair,event_charge,event_catalogue,event_machine,event_same_dates,event_same_service,event_same_item,event_stop_removed,event_unrevised,event_hidden,event_outdated,event_forced,event_slow strict_repair,strict,routine,strict_machine,strict_same_dates,strict_same_service,strict_same_item,strict_blank,strict_misprice,strict_fresh
```

第二次机会显示早先的题目、无法执行或历史收益不稳定的原因，以及两段均有历史支持的记录名称。真实反馈、移位反馈、去掉显示的收益和去掉旧问题可相互对比。无分数组仍有经过历史筛选的目录。选择缺少完整字段时不能用相近单词顶替，保留未识别记录。当前先验概率最高的两个类别决定进入哪个冲突情境。三种配对对照依次在相同日期选择任意合格记录、相同服务类型和相同来源产品。费用按单个索引查询定义，原始返回条数另计。该组检验能否在已学会的目录内纠错，不能单独验证开放网络自由改写的价值。

首次短名解析的 238 条去重回答中，233 条带完整字段说明，5 条放弃。原解析全部未识别为可执行请求，原始结果保存在 `renewseq`。下列操作只重新校验完整索引行。完整描述须与说明一致，附加的分数必须在同一提示中逐字出现。无法满足的行保持未识别，不截取相似词回填。

```bash
bash run.sh value_fullreply.py orders cal
bash run.sh value_fullreply.py pay cal
bash run.sh value_family.py fullreply charge event_repair,event,strict,routine,event_blank,event_misprice,event_fresh,event_pooled,event_wrong_pair,event_charge,event_catalogue,event_machine,event_same_dates,event_same_service,event_same_item,event_stop_removed,event_unrevised,event_abbreviated,event_hidden,event_outdated,event_forced,event_slow strict_repair,strict,routine,strict_machine,strict_same_dates,strict_same_service,strict_same_item,strict_blank,strict_misprice,strict_fresh
bash run.sh value_reasons.py
```

| 七项训练期校准 | 额外查询 | 未返回 | 返回后不改 | 修改概率 | 宏 F1 (%) |
|---|---:|---:|---:|---:|---:|
| 已有事件方案 | 0 | 0 | 0 | 0 | 77.981 |
| 全库自动追加 | 297 | 5 | 191 | 101 | 76.794 |
| 自动追加，匹配请求日期 | 246 | 5 | 148 | 93 | 76.720 |
| 进一步匹配服务类型 | 246 | 4 | 147 | 95 | 76.876 |
| 进一步匹配具体产品 | 246 | 4 | 145 | 97 | 77.454 |
| 重新选题，隐藏收益数值 | 165 | 3 | 62 | 100 | 77.486 |
| 重新选题，打乱显示收益 | 179 | 2 | 78 | 99 | 77.297 |
| 重新选题，不告诉旧问题 | 255 | 4 | 147 | 104 | 77.216 |
| 重新选题，真实反馈 | 246 | 4 | 138 | 104 | 77.438 |
| 真实反馈，放弃读后判断 | 246 | 4 | 13 | 229 | 77.500 |

- 真实反馈组 60 个情境均成功指定字段，其他三组有一次不明字段和五次主动放弃。按时点决策仍有不搜及查后保留。真实反馈比相同日期的自动组高 0.719 个百分点，块长 8 的同时区间 [−0.182, 1.822]，改对 8、改错 1。相同产品时为 −0.015 [−0.210, 0.128]，各改 1。相对不追加低 0.543 [−1.345, 0.026]，改对 1、改错 8。不应把选题差异宣传为净增益。
- 多数票在纽约 6 次误将无雨改为有雨。按最高降水预报时段回查，4 次最可能类型为非液态，另 2 次仍为液态。此前已结算的记录中，纽约第二段 74 个至少一个站点最高读数指向其他类型的时点有 8 个实际下雨。各站点集合可能交叠，禁止把这些直接当成互斥事件。数值见 `witness/questions`。这是失败原因诊断，不从 6 个误例校准门限。

### 从同类错误中提出补充问题

```bash
bash run.sh value_qualification.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_qualification.py ask --physical=0
bash run.sh value_qualification.py read
```

候选集继承两段收益共同筛过的产品。提案者只能读最早一段的示例。先找到预测类别相同、真实结局相反、概率分布及首项读数相近的一对历史记录，再让模型从这一发布里提出原读数可能不成立的条件。三个对照分别交换两条记录的附加字段值、拿掉示例、只提一般的相关性问题。每个问题最多三个字段，保留自由文本。这里执行的是查阅同一张资料的字段，不能把附随的自然语言当成一次新的网页检索。

```bash
bash run.sh value_concurrent.py
bash run.sh value_conditionalbid.py cal
bash run.sh value_family.py conditionalbid mechanism event_actual_concurrent_feedback_revise,event,strict,routine,event_actual_original,event_actual_alone,event_control_concurrent_feedback_revise,event_actual_concurrent_shuffled_revise,event_actual_concurrent_zero_revise,event_actual_concurrent_literal_revise,event_actual_concurrent_history_revise,event_actual_concurrent_keyword_revise,event_actual_concurrent_all_revise,event_actual_offtime_feedback_revise event_actual_concurrent_feedback_veto,event,strict,routine,event_actual_original,event_actual_alone,event_control_concurrent_feedback_veto,event_actual_concurrent_shuffled_veto,event_actual_concurrent_zero_veto,event_actual_concurrent_literal_veto,event_actual_concurrent_history_veto,event_actual_concurrent_keyword_veto,event_actual_concurrent_all_veto,event_actual_offtime_feedback_veto event_actual_concurrent_feedback_must_verify,event,strict,routine,event_actual_original,event_actual_alone,event_control_concurrent_feedback_must_verify,event_actual_concurrent_shuffled_must_verify,event_actual_concurrent_zero_must_verify,event_actual_concurrent_literal_must_verify,event_actual_concurrent_history_must_verify,event_actual_concurrent_keyword_must_verify,event_actual_concurrent_all_must_verify,event_actual_offtime_feedback_must_verify event_actual_concurrent_feedback_joint,event,strict,routine,event_actual_original,event_actual_alone,event_control_concurrent_feedback_joint,event_actual_concurrent_shuffled_joint,event_actual_concurrent_zero_joint,event_actual_concurrent_literal_joint,event_actual_concurrent_history_joint,event_actual_concurrent_keyword_joint,event_actual_concurrent_all_joint,event_actual_offtime_feedback_joint
bash run.sh value_falsealarm.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_falsealarm.py ask --physical=0
bash run.sh value_falsealarm.py bind
bash run.sh value_secondopinion.py
bash run.sh value_recheckbid.py cal
bash run.sh value_family.py recheckbid prior event_actual_damage_revise,event,strict,routine,event_actual_original,event_actual_alone,event_control_damage_revise,event_actual_reverse_revise,event_actual_prior_revise,event_actual_before_revise,event_actual_old_revise,event_actual_old_zero_revise,event_actual_identical_width_revise,event_actual_overlap_revise,event_actual_offset_revise event_actual_damage_veto,event,strict,routine,event_actual_original,event_actual_alone,event_control_damage_veto,event_actual_reverse_veto,event_actual_prior_veto,event_actual_before_veto,event_actual_old_veto,event_actual_old_zero_veto,event_actual_identical_width_veto,event_actual_overlap_veto,event_actual_offset_veto event_actual_damage_must_verify,event,strict,routine,event_actual_original,event_actual_alone,event_control_damage_must_verify,event_actual_reverse_must_verify,event_actual_prior_must_verify,event_actual_before_must_verify,event_actual_old_must_verify,event_actual_old_zero_must_verify,event_actual_identical_width_must_verify,event_actual_overlap_must_verify,event_actual_offset_must_verify event_actual_damage_joint,event,strict,routine,event_actual_original,event_actual_alone,event_control_damage_joint,event_actual_reverse_joint,event_actual_prior_joint,event_actual_before_joint,event_actual_old_joint,event_actual_old_zero_joint,event_actual_identical_width_joint,event_actual_overlap_joint,event_actual_offset_joint
```

- 字典中有 66 个可以查附加字段的候选。首次要求同时写字段名与问句。真实反馈、打乱案例、无案例和一般相关性依次有 23、25、39、10 个同时符合语法的提案。只执行预先出现的字段名，提案中的自然语言与数值不作为当前证据。峰值读数取峰值当时的细项，均值取同一段的均值，变化量取同一首尾，另有全时段均值和相互作用项。所有条件变量都先去掉已经能从原概率和首个读数预测的部分。条件检验由训练第二段每 16 个时点回看已结算结果，要求加入条件后的半平方损失改善且分类净收益不降低。选题继承两段筛选结果，所以这里仅作训练，不能当作独立证明。代价为同一产品的额外字段及计算，读入量并不一定相等。
- 关联额外交易数据时发现最前一条支持记录没有决策时钟，且所有资料均为空。现检查空记录必须无交易值，非空均要求提前可见。修复前已有 48 份旧档案时间校验与新增交易分支无关，按原代码摘要及文件哈希复用。此前结果不覆盖。
- 第二次将首案例换成“采用该读数后实际增加损失最多的时点”，再配方向、原分布和结局有可比性的成功时点。仅要求写字段清单。真实反馈通过 65/66 个，打乱 65/66 个，只给原提案 60/66 个，不给提案 63/66 个。给第一次输出另加严格的纯字段清单解析，真实组可执行 46/66 个，无案例 59/66 个。只要含未知字段就整条拒绝。未增加第二次模型推理。125 份完全相同的条件历史继续引用首次结果。
- 在原 246 个追加请求上，区分“同时满足历史收益后允许再改”“条件矛盾时只撤回该次修改”“两者方向一致才准修改”和“始终加入”。首次真实反馈的宏 F1 依次为 77.444%、77.623%、77.836%、76.561%。与打乱反馈的前三项分类一致。第二次真实反馈依次为 77.438%、77.760%、77.773%、76.888%。要求一致时，打乱 77.820%，等宽自动条件 77.869%。相对原先只读首项多 0.335 个百分点，组内同时区间 [−0.079, 1.078]。相对不追加资料的事件方案少 0.208 [−0.665, 0.146]，多数票改对 0、改错 4。尚无净增益证据。复查 `diagnosis/contrast/conditionalbid/mechanism`、`diagnosis/contrast/recheckbid/prior` 和 `witness/verification`。

### 保留正文位置的检索与遮蔽

```bash
bash run.sh value_passagebank.py
bash run.sh value_phraseplanseq.py first
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_phraseplanseq.py ask --physical=0
bash run.sh value_phraseplanseq.py sign
bash run.sh value_directquote.py fit cal
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessline.py fit read --physical=0
```

按归档表示保留 45,749 份材料的精确字符范围，共 1,641,068 个片段。包含已按有效期还原的地方预报和航空预报。索引表示不等同于独立发布数。每次只引用已公开、当时可用的版本，同内容去重。仅用当前可见集合计算词频权重，检索全表按字数归一并按时效衰减。原训练前段中，先对每个时点是否包含一个词做二值统计，再检查该词与条件误差的联系在先后两段是否同向。分数和检索历史只取拟合后段开始前已经结算的样本。提示含案例、历史关键词、原问题与常规信息名称，9B 自主生成词串或放弃。真实、平移误差和无案例共 90 个提示，提出 14、11、15 个查询，保留所有放弃。统计组直接用误差词，另含原题和原题加目标类别及调查目的的对照。所有组共享语料及排名公式。

```bash
bash run.sh value_quotationaudit.py fit cal
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_deletions.py fit delete --physical=1
```

读者不知道检索词、命中位置和原预测。删除组仅将同一截取上下文中的命中片段换成占位文字。保留问题、决策日、预测起止时间、发布时间、署名、标题与其余上下文。每个提示哈希只推理一次。遮蔽使用单独的缓存和锁，检查与原文提示没有交集。两种输入共享同一模型及解码设置。读者有专门的证据不足类别。

在拟合段假设每个有效问题在每个可见时点均执行一次，真实误差反馈组共 2,570 次，返回 2,252 次，664 次含全部有效词。删掉命中片段后 926 次在剩余段落中仍可找到全部原命中词，904 次无剩余命中词。计数未含标题。此处是检索审计，实际按时点选择的预算另计。明确要求 SFO 航空预报的检索返回 169 次，仅 1 次取回该类公告。后续将请求范围与正文词分开处理。

### 将查询对象与用词分开，并在执行前锁定比较

在前轮冻结的校准结果中，保留固定常规背景、强自动检索和已更新公告版本的事件方案。先生成后者在训练尾段的预测。以下命令只生成预测和无标签出处记录，不打开训练尾段结局。

```bash
bash run.sh value_lexfetch.py review
bash run.sh value_lexbid.py review
bash run.sh value_amendindex.py review
bash run.sh value_amendbid.py review
bash run.sh value_liveissue.py review
bash run.sh value_livebid.py review
bash run.sh value_livepair.py assemble review
```

```bash
bash run.sh value_addresscue.py draft
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_addresscue.py write --physical=0
bash run.sh value_addresscue.py sign
bash run.sh value_telegraph.py fit cal
```

对前一轮自由生成的每条草稿，先在拟合段开始的 2/5 处划线，只用线前已结算的历史。由当时可见的材料构建来源和标题目录，记录每条草稿返回的产品类别、有效词、覆盖与高估低估案例。9B 可以放弃、改写、改主题、明确指定可见类别或发布者，也可保留任意来源。平移误差、无结局、无草稿三组分别控制反馈。显式限制仅使用目录内的产品和发布者。无法解析的请求拒绝执行。搜索词默认直接在正文中匹配，指定来源但没有命中正文时只读该来源最新公告的开头，并记录这一回退。对照保留相同的来源权限和回退。给定相同的发布时间与来源，分别使用原问题、历史误差词、前次查询、连同目标和任务的长问题、空词表，使改写、定位和简单地打开公告可区分。

旧金山例子的来源预检在拟合段 234 个时点中，227 个能取到 KSFO 合规航空预报。原词中 23 次通过正文召回，204 次仅定位到公告。其余 7 次没有符合范围的公告。此计数未使用预测分数。

### 一次请求的收益和保留原预测

1. 读者对各个候选类别和证据不足给出概率。默认仅当某个结果的概率严格大于证据不足时，允许它作为方向证据。去掉类别均值，保留证据质量。只用过去已结算的数据，在原发布的预测上估计新增方向与误差之间的关系，先扣除常数和原预测可解释的变化。回归的校正项仅用于估计价格。恒定方向、负收益、缺失不产生正系数。单类最大调整为 log(2)。
2. 前 2/5 之后每 16 个时点向前走一次。每次只使用本块首个决策前已结束的窗口。记录历次调整前后概率损失、净改对数、是否实际变化和方向。每条查询用同一规则决定能否购买，需同时有全局与相似原预测的历史收益，并有足够次数。若所有可行修正都不可能改变任何一个训练种子的类别，保留原预测。符合条件的候选中只发出一个请求。被记录为缺失、证据不足、或历史上同方向修正不合格时，逐位保留既有概率。
3. 控制组包含取消事前拒绝、取消读后方向把关、平移历史回报、仅用历史词或原问题、只遮命中段、删除后支持消失才允许调整。额外比较让自动候选加入或移出相同决策集合，完全相同的出价优先选自动。所有可行动日期上的候选读取属于离线消融成本，每个方法的执行成本单独报告。同预算自动组逐日匹配自主请求，未命中也计费。某个同题无反馈对照主动放弃的情形单列，不能当作等请求量。
4. 直接把上述规则用于三种冻结的起始状态，分别检验固定常规背景、强自动检索、既有事件方案。每种状态的比较只涉及追加请求。历史价格均在常规背景上估计，转用更强的起始状态时不会重新估计。候选的读取覆盖任一状态有机会改变决策的全部时点，未读的时点一致保留，全体时点仍参与评估。原训练期尾段未打开答案。下列比较仅在多次用于研究的校准段开展，组内同时区间没有消除过往方案探索造成的选择偏差。

其中 initial 的拟合段推理使用上节原文与遮蔽命令。address 的拟合段在执行其 settle 之前额外运行下列命令，缓存命中时不重复推理。

```bash
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_linebatch.py address fit read --physical=0
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_linebatch.py address fit delete --physical=1
```

```bash
for plan in initial address; do
  bash run.sh value_linebatch.py "$plan" settle
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_linebatch.py "$plan" cal read --physical=0
  bash ../event_replay7/ready_gpu.sh 1 3
  CUDA_VISIBLE_DEVICES=3 bash run.sh value_linebatch.py "$plan" cal delete --physical=1
  bash run.sh value_linetrial.py "$plan" cal
done
bash run.sh value_family.py linefirst mechanism routine_autonomous,routine,routine_statistical,routine_auto,routine_erase,routine_fixed,routine_use,routine_shuffle,routine_history_same,routine_raw_same,routine_standard_same,routine_placebo_same,routine_blind_same routine_pool,routine,routine_statistical,routine_equal,routine_pool_erase routine_autonomous_essential,routine,routine_statistical_essential strict_autonomous,strict,strict_statistical,strict_auto,strict_erase,strict_fixed,strict_use,strict_shuffle,strict_history_same,strict_raw_same,strict_standard_same,strict_placebo_same,strict_blind_same strict_pool,strict,strict_statistical,strict_equal,strict_pool_erase strict_autonomous_essential,strict,strict_statistical_essential event_autonomous,event,event_statistical,event_auto,event_erase,event_fixed,event_use,event_shuffle,event_history_same,event_raw_same,event_standard_same,event_placebo_same,event_blind_same event_pool,event,event_statistical,event_equal,event_pool_erase event_autonomous_essential,event,event_statistical_essential
bash run.sh value_family.py lineaddress mechanism routine_autonomous,routine,routine_statistical,routine_auto,routine_erase,routine_fixed,routine_use,routine_shuffle,routine_misled_same,routine_unpriced_same,routine_catalog_same,routine_unbound_same,routine_indexed_same,routine_question_same,routine_unchanged_same,routine_subjects_same,routine_typed_same,routine_anchor_same,routine_error_same routine_pool,routine,routine_statistical,routine_equal,routine_pool_erase routine_autonomous_essential,routine,routine_statistical_essential strict_autonomous,strict,strict_statistical,strict_auto,strict_erase,strict_fixed,strict_use,strict_shuffle,strict_misled_same,strict_unpriced_same,strict_catalog_same,strict_unbound_same,strict_indexed_same,strict_question_same,strict_unchanged_same,strict_subjects_same,strict_typed_same,strict_anchor_same,strict_error_same strict_pool,strict,strict_statistical,strict_equal,strict_pool_erase strict_autonomous_essential,strict,strict_statistical_essential event_autonomous,event,event_statistical,event_auto,event_erase,event_fixed,event_use,event_shuffle,event_misled_same,event_unpriced_same,event_catalog_same,event_unbound_same,event_indexed_same,event_question_same,event_unchanged_same,event_subjects_same,event_typed_same,event_anchor_same,event_error_same event_pool,event,event_statistical,event_equal,event_pool_erase event_autonomous_essential,event,event_statistical_essential
```

### 原检索词指向的指数与代理产品

```bash
bash run.sh value_cashsource.py
bash run.sh value_cashclock.py audit
bash run.sh value_cashclock.py prepare
bash run.sh value_cashreceipt.py
```

- 原检索有“标普盘中波动”被词频算法分配到 VXX 的情况。以[第三方标普指数分钟档固定版本](https://huggingface.co/datasets/thillsss/SPX-MES-VIX-data/tree/7a6df54b09f48496f5c3905927a12d255131bf42)补齐对应标的的盘中变化。只保存本地副本，按发布目录检验大小和内容摘要。断点续传只请求缺失的块。未使用回溯调整的期货连续合约。这个档案不提供成交量，不能回答量价问题。它不能证明当时网络发布的精确时间。
- 不使用任何预测标签校时。用 [FRED 的 SP500 日收盘参考](https://fred.stlouisfed.org/series/SP500) 仅核对 2019 年 252 个收盘价。251 个误差小于 0.1 个基点。用另一档案 SPY 仅核对当年日内钟，在冬令和夏令分别比较同时、提前和延后 1、5、60 分钟的五分钟对数变化。两段均在同时相关最高，分别约 0.9918。按芝加哥时间的分钟开始值，完成后延迟 15 分钟，取截止时点前 20 分钟结束的观察窗口。680 个决策时钟中有 680 个满足最近五分钟有记录，包含 250,699 个可读分钟。每个有对应时钟的任务使用完全相同的目录。
- 对方向、振幅、波动、区间位置分别计算本交易段、60 分钟和 30 分钟的读数。沿用此前每 16 个时点顺序更新的规则。较前段和较后段都能通过历史收益条件的新增问题，两个有对应时钟的任务各为 0/12。日经有五个问题只在后段通过。未据此放松标准。仪表记录位于 `public_markets/index_levels`，没有增加校准段或训练尾段的标签评分。

### 从文章里的陈述学习增量

直接阅读的拟合段有 6,583 个不同位置，合并相同的输入后，原文使用 6,034 个读数，遮蔽用 6,583 个。对有真实误差反馈的全部候选按时点展开，纽约、旧金山、休斯敦分别检索到 644、637、511 次。读者给明确类别 458、332、382 次，遮蔽后支持消失或转向的只有 48、43、102 次。对标普、日经和流感阳性率，分别检索到 304、0、156 次，明确类别均为 0。休斯敦原文的 382 次明确判断中有 362 个指向降雨。直接采用查询方向会将大量风险提示当作发生的证据。以上次数包含交叉问题、重复报道的暴露，并非独立样本。

- 同一批读数额外学习给定原预测后的条件变化。只在较早已结束的窗口内作秩标准化、扣除原概率与原概率平方的影响，再对截断的残余信号用带正则的多项回归作一步更新。不设有利方向。默认遇到证据不足直接保持原预测，使用低置信概率也属于独立的敏感性对照。
- 对首轮原文重放，需全局有正的概率收益、净改对数非负、至少 12 次非零修正的查询位置共 24 个，含纽约 1 个、旧金山 3 个有真实反馈的查询。旧金山包含同词重复。没有将它们计为独立验证。
- 另让 9B 先给出一条单篇材料能够核实的中间陈述，再独立生成检索词。任务与原始信息对所有策略相同。先用起步历史按原概率方差选一个焦点，分别试探先行事实与可能误报的条件。平移误差保留相同的初稿和查询记录，控制新增反馈，无反馈组只给任务、目标、档案类型及普通输入。正文读者仅接收陈述、对应发行时间、署名、标题及片段，判断支持、反驳或证据不足。无目标类别、答案、原预测、检索词或分组。重复命中相同文字的输入按哈希共享。
- 检索对照在相同陈述下替换为原题、历史词、旧搜索词、陈述原句。分别比较让每项学习自己的读数映射，以及只换返回的读数、冻结自主组的历史映射和方向门控。保留无反馈、错位反馈的独立模型对照。原题和历史词的自动检索也可以读同一陈述，因此衡量的是实际检索方式的增量。跨问题的对应提案若选择放弃则不计为付费，另记录成本。
- 第一轮的三项起点及全部样本不变。下列过程需事先完成对应的原文与遮蔽读取。按实际空闲的 3090 运行，每次启动前核对物理和逻辑映射。获取已有的训练目标只用于拟合和校准，训练尾段不打开。

```bash
bash run.sh value_proposition.py cases
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_proposition.py ask --physical=0
bash run.sh value_proposition.py parse
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_proposition.py write --physical=0
bash run.sh value_proposition.py seal
for stage in fit cal; do
  bash run.sh value_factfinder.py "$stage" search
  for arm in factual placebo; do
    bash ../event_replay7/ready_gpu.sh 0 2
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_factfinder.py "$stage" "$arm" read --physical=0
  done
done
for plan in initial address proposition; do
  bash run.sh value_conditionedvoice.py "$plan"
  bash run.sh value_facttrade.py "$plan" cal
done
bash run.sh value_family.py reported mechanism routine_autonomous,routine,routine_statistical,routine_auto,routine_erase,routine_fixed,routine_use,routine_shuffle,routine_history_same,routine_raw_same,routine_standard_same,routine_placebo_same,routine_blind_same routine_pool,routine,routine_statistical,routine_equal,routine_pool_erase routine_grade_autonomous,routine,routine_grade_statistical strict_autonomous,strict,strict_statistical,strict_auto,strict_erase,strict_fixed,strict_use,strict_shuffle,strict_history_same,strict_raw_same,strict_standard_same,strict_placebo_same,strict_blind_same strict_pool,strict,strict_statistical,strict_equal,strict_pool_erase strict_grade_autonomous,strict,strict_grade_statistical event_autonomous,event,event_statistical,event_auto,event_erase,event_fixed,event_use,event_shuffle,event_history_same,event_raw_same,event_standard_same,event_placebo_same,event_blind_same event_pool,event,event_statistical,event_equal,event_pool_erase event_grade_autonomous,event,event_grade_statistical
bash run.sh value_family.py reportedaddress mechanism routine_autonomous,routine,routine_statistical,routine_auto,routine_erase,routine_fixed,routine_use,routine_shuffle,routine_misled_same,routine_unpriced_same,routine_catalog_same,routine_unbound_same,routine_indexed_same,routine_question_same,routine_unchanged_same,routine_subjects_same,routine_typed_same,routine_anchor_same,routine_error_same routine_pool,routine,routine_statistical,routine_equal,routine_pool_erase routine_grade_autonomous,routine,routine_grade_statistical strict_autonomous,strict,strict_statistical,strict_auto,strict_erase,strict_fixed,strict_use,strict_shuffle,strict_misled_same,strict_unpriced_same,strict_catalog_same,strict_unbound_same,strict_indexed_same,strict_question_same,strict_unchanged_same,strict_subjects_same,strict_typed_same,strict_anchor_same,strict_error_same strict_pool,strict,strict_statistical,strict_equal,strict_pool_erase strict_grade_autonomous,strict,strict_grade_statistical event_autonomous,event,event_statistical,event_auto,event_erase,event_fixed,event_use,event_shuffle,event_misled_same,event_unpriced_same,event_catalog_same,event_unbound_same,event_indexed_same,event_question_same,event_unchanged_same,event_subjects_same,event_typed_same,event_anchor_same,event_error_same event_pool,event,event_statistical,event_equal,event_pool_erase event_grade_autonomous,event,event_grade_statistical
bash run.sh value_family.py reportedfact mechanism routine_autonomous,routine,routine_statistical,routine_auto,routine_fixed,routine_use,routine_shuffle,routine_history_same,routine_raw_same,routine_earlier_same,routine_literal_same,routine_placebo_same,routine_blind_same,routine_literal_retarget,routine_raw_retarget,routine_history_retarget routine_pool,routine,routine_statistical,routine_equal routine_grade_autonomous,routine,routine_grade_statistical strict_autonomous,strict,strict_statistical,strict_auto,strict_fixed,strict_use,strict_shuffle,strict_history_same,strict_raw_same,strict_earlier_same,strict_literal_same,strict_placebo_same,strict_blind_same,strict_literal_retarget,strict_raw_retarget,strict_history_retarget strict_pool,strict,strict_statistical,strict_equal strict_grade_autonomous,strict,strict_grade_statistical event_autonomous,event,event_statistical,event_auto,event_fixed,event_use,event_shuffle,event_history_same,event_raw_same,event_earlier_same,event_literal_same,event_placebo_same,event_blind_same,event_literal_retarget,event_raw_retarget,event_history_retarget event_pool,event,event_statistical,event_equal event_grade_autonomous,event,event_grade_statistical
```

来源反馈用“来源 | 检索词”这一行格式。底层的通用自由词解码器只认识没有竖线的纯词串，不能使用其计数作为解析率。冻结的专用解析器按一条竖线、目录授权和有效词认定，四组依次为 27、27、26、21 条可执行，分母均为 30。实际反馈有 13 种去重后的来源与词组合，12 条带年份或星期。它们是检索词，不能另行移动查询时钟。曾生成 CDC 而目录按 flu 收录的 3 项不作替换，原样保留失败。未将旧日期或代称不一致解释成新证据。

### 比较两个步骤的实际消耗和贡献

```bash
bash run.sh value_tworeceipts.py initial cal
bash run.sh value_family.py tworeceipts decomposition open_aa,routine,strict,open_mm,open_am,open_ma,open_oa,open_an,open_aa_unique open_an,routine,strict,open_mn,open_on open_aa_unique,open_mm_unique even_aa,routine,strict,even_mm,even_am,even_ma,even_oa,even_an,even_aa_unique even_an,routine,strict,even_mn,even_on even_aa_unique,even_mm_unique open_aa,open_ar,open_ax,open_au,even_aa
```

以下为探索时反复使用的 1,067 个训练校准时点。表内每个方法覆盖同一批七任务样本。后两次检索共用事前确定的查询时钟。自动对照得到相同的机会和服务类型，独立开销较低的原强自动另列。完整比较是对已有结果的事后拆解，不能当成一次新留出检验。先前的推理不重跑。

- 仅在常规背景上，直接将 9B 的支持方向用于修正，收益筛选选择不查，宏 F1 为 75.8116%。取消事前放弃后发出 298 个请求，29 次未命中，143 次未给明确判断，108 次不采纳，18 次改概率，零次改类别。再去掉方向把关并用固定强度直接采用时，宏 F1 降至 74.3210%。后者变更多项设置。
- 相同读数改为学习条件增量后，自主组 99 次查询中 15 次未命中，28 次证据不足，16 次读后不采纳，40 次改概率，只有旧金山 4 个时点改变至少一个种子的类别。三种子多数票净改对 1 例。纽约 18 个查询均无概率修改。70 次请求 SFO 航空预报只找到 1 份该类材料，其余有 48 份地区讨论、4 份分区预报、2 份风险展望和 15 次未命中。讨论不能作为航空预报引用。
- 相对固定背景、同日同样 99 次检索的自动组、遮命中段、直接用原题、无训练反馈、错位反馈，分别为 +0.158、+0.145、+0.190、+0.261、+0.267、+0.018 个百分点。同日期自动检索差值校正区间为 [−0.091, +0.586]。查 298 次并保留读后把关时为 75.9695%，查 99 次也是 75.9695%。只去掉读后方向门控为 75.9633%。相同做法用于原强自动，宏 F1 从 77.2424% 到 77.4002%。已有事件方案上从 77.9811% 到 78.0474%，第二次提问的错位反馈为 78.1603%，不能证明追加搜索已学到独有的反馈价值。

| 第一次事件检索 | 第二次读段落 | 自然交付宏 F1 % | 匹配交付宏 F1 % |
|---|---|---:|---:|
| 自动 | 自动 | 77.3779 | 77.4147 |
| 自主 | 自动 | 77.9483 | 77.8117 |
| 自动 | 自主 | 77.5227 | 77.5595 |
| 自主 | 自主 | 78.0474 | 77.9108 |

四组都含 248 次共用请求和 196 次基础自动请求，随后追加 165 和 94 次，共 703 次。有 24 个时点两次都追加。自然交付的自主组读了 136 篇次公告与 2,131 条讨论，自动组为 129 与 2,406。两轮命中同一文件的分别为 13 与 7 次。事后把交付量对齐到各 121 篇次和 2,131 条，第一轮各 53 篇次，第二轮各 68 篇次，仍收取全部未命中费用。第二轮自主 15 次实际缺失、11 次为匹配交付而不使用，自动分别为 18 和 8。按同一时点的文件标识再拒绝重复命中不改变宏 F1。材料数量相同不代表字数或总词元相同。匹配交付只能用作离线机制对照。

| 完整自主相对对照 | 差值，百分点 | 块长 8 同时 95% 区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|
| 固定背景 | +2.236 | [0.379, 4.402] | 25 / 14 | 0.1081 |
| 原 444 次强自动 | +0.805 | [0.013, 1.781] | 11 / 3 | 0.0574 |
| 同时点 703 次自动 | +0.669 | [−0.016, 1.521] | 8 / 1 | 0.0391 |
| 两边再对齐交付量 | +0.496 | [−0.137, 1.315] | 6 / 1 | 0.1250 |

精确 p 未作多重比较调整。表内四项调整后均为 1。自然交付相对同请求自动的同时区间在块长 4、16 时为 [−0.044, 1.708]、[−0.005, 1.395]。匹配交付分别为 [−0.163, 1.492]、[−0.139, 1.209]。自然交付三种子宏 F1 为 78.047% ± 0.649%，同请求自动 77.378% ± 0.590%。匹配交付后 77.911% ± 0.585% 和 77.415% ± 0.607%。两种口径三种子的差值均为正，仍不能保证时间泛化。

把先换哪一步的两种次序等权平均，自然交付的 +0.669 中第一次贡献 +0.548，第二次 +0.122。匹配交付时第一次 +0.374，第二次 +0.122。它们表示冻结检索路径替换的差值，不能把第一次全部归于自进化选题，也不能把第二次全部归于写词。匹配交付后把第一次换回初次方案只差 +0.022。逐任务 F1、κ、平衡准确率、AUROC、分种子指标和全部比较在 `diagnosis/contrast/tworeceipts/decomposition`。请求和交付明细在 `testimony/accounting/both/initial/cal`。

逐时点核对三训练种子的多数决定。匹配交付相对两次都自动的 6 个净对照胜例中，纽约 2 例纠正原强自动错误，标普 3 例及旧金山 1 例保留原强自动正确的决定而两次自动改错。另有纽约 1 例是两次自动纠正原错而自主未纠正。没有证据说明所有改进都来自获得了新的正确方向。

### 纠错机会与损害风险

```bash
bash run.sh value_transferguard.py cal
bash run.sh value_family.py transferguard original open_a_joint,routine,strict,open_m_joint,open_m_raw,open_a_raw,open_a_repair,open_a_defend,open_a_rare,open_a_shift open_m_joint,open_m_raw,strict open_a_only_joint,open_m_only_joint,open_a_only_raw,strict even_a_joint,routine,strict,even_m_joint,even_m_raw,even_a_raw,even_a_repair,even_a_defend,even_a_rare,even_a_shift even_m_joint,even_m_raw,strict even_a_only_joint,even_m_only_joint,even_a_only_raw,strict
bash run.sh value_packetcredit.py initial
```

第一步保留原先的动作、查询结果、时点和费用，只在准备改变分类时，分别从过去估计两类信号的出现率。设原判为 b，拟改为 c。用较早的拟合期记录中原判相同的时点，分别计算真实为 c、真实为 b 时，这一查询使 c 相对 b 得分上升的频率。按预测分布相似度加权，每类加一个按共同频率计的伪时点。用两者比值更新 b 和 c 之间的相对概率，保留两类合计概率，用既有决策函数比较。任一类历史缺失或未通过时，回到原判的完整概率。只学纠错或防误改的版本分别将另一项固定为共同频率。稀疏版只计历史实际从 b 切换为 c，错位版将已到期的拟合期结局整体循环平移一半。第二轮复用锁定的请求、同一份材料与相同采纳方法，在第一轮的新状态上计算。校准期共 1,067 条，各方法均保留所有分配时点。拟合时回放的是常规背景上的早期动作，不能保证直接转用到更强起点仍然有效。

| 训练期校准宏 F1 % | 原采纳 | 同时学习两项 | 只学纠错 | 只学防误改 | 只计分类改变 | 错位 |
|---|---:|---:|---:|---:|---:|---:|
| 自主，按实际返回 | 78.047 | 77.680 | 77.515 | 77.520 | 77.927 | 77.466 |
| 自主，两轮均对齐交付量 | 77.911 | 77.680 | 77.515 | 77.520 | 77.859 | 77.466 |
| 同时点自动，按实际返回 | 77.378 | 77.426 | 77.261 | 77.287 | 77.565 | 77.327 |
| 同时点自动，两轮均对齐交付量 | 77.415 | 77.448 | 77.284 | 77.310 | 77.586 | 77.343 |

按实际交付，第一轮自主的 24 个被拦截改判中，放行时会有 21 个改对、3 个改错。按种子逐次计数，涉及 18 个时点，不能当作 24 个独立观测。两轮后对原自主 −0.368 个百分点，块长 8 同时区间 [−0.863, 0.028]。相对应用相同规则的自动组 +0.254 [−0.094, 0.739]。对齐交付后分别为 −0.231 [−0.668, 0.112] 和 +0.232 [−0.109, 0.713]。保留原方法。详见 `diagnosis/transferguard/cal` 和 `diagnosis/contrast/transferguard/original`。

### 按返回的原始记录核对两次搜索

以第一步完整记录序列的散列和第二步文章编号核对，未交付用空标记。将全体日期分为两次收到的编号均相同、条数相同而至少一项编号不同、至少一项条数不同三组。对两组冻结的预测，按三组日期的六种替换顺序平均，重算七任务宏 F1。这里使用真实返回结果分解已有差值，实际搜索前无法知道所属组。相同文章仍可能截取不同片段、检测不同词或使用不同读取规则。不同编号也可能包含相同事实。不能把差值当成单独换原文的因果效应。

| 自主相对同时点自动，百分点 | 同编号或同缺失 | 同量不同编号 | 交付量不同 | 合计 |
|---|---:|---:|---:|---:|
| 直接替换两步，按实际返回 | +0.079 | +0.199 | +0.392 | +0.669 |
| 直接替换两步，先对齐交付 | +0.011 | +0.485 | 0 | +0.496 |
| 对齐交付，平均先后次序的第一步 | −0.023 | +0.397 | 0 | +0.374 |
| 对齐交付，平均先后次序的第二步 | +0.056 | +0.066 | 0 | +0.122 |

直接替换和分别替换两步使用不同的分组，只有合计应一致。对齐交付后，第一步 134 次有材料，其中自主与统计查询有 34 次取回不同记录，第二步 68 次有材料，其中 13 次取回不同文章。两步合计 47 个日期取回过不同记录，44 个有概率差异，10 个有至少一个种子分类不同，多数票赢 5 输 0。赢的 5 个中，1 个纠正原强自动，4 个保留原强自动已判对的类别。全流程等量不同记录贡献 +0.485，未调整区间 [0.055, 0.976]，对本分析 72 个量同时校正后为 [−0.088, 1.336]。第一步对初版自主只在一次等量请求换了材料，全部修订合计 +0.022。诊断输出在 `diagnosis/packetcredit/initial`。上述结论均来自反复探索的训练校准段，未使用训练尾段及原验证、原测试的标签。

### 交换材料，固定接收方的判读规则

```bash
bash run.sh value_switchreader.py initial cal
bash run.sh value_family.py switchreader held aa_aa,routine,strict,mm_mm,mm_aa,mm_aa_zero,aa_mm,am_aa,ma_aa,aa_am,aa_ma aa_mm,mm_mm aa_mm_zero,mm_mm mm_aa,mm_mm one_aa,one_mm,one_ma,one_ma_zero,one_am,strict one_am,one_mm one_am_zero,one_mm one_ma,one_mm
bash run.sh value_switchcredit.py initial
```

这一对照检验上节同量不同记录的效应中有多少可归于换材料。限制在同日、同服务、同数量的两次追加请求，仍然给未请求、未共同收到材料的每个样本评分。对每轮独立组合材料提供方和判读方。第一轮在提供方取回的原文中重新测量接收方关心的词，讨论则读取提供方的实际消息序列。接收方使用自身此前学到的测量、修正和拒绝逻辑。第二轮传递完整的 9B 类别向量，其输入含片段和题目，不含搜索词。接收方从向量中取自己要核实的类别，复用其早期证据价格与修正规则。两轮均按锁定的查询时点提供材料，第二轮在第一轮更新后的预测上判读。查询总数仍为 703。交换是事后匹配诊断，不能在搜索前知道会共同收到多少材料。

| 两轮交付都已匹配，七项平均 | 自动判读 | 自主判读 |
|---|---:|---:|
| 自动找材料，宏 F1 % | 77.415 | 77.858 |
| 自主找材料，宏 F1 % | 77.694 | 77.911 |
| 自动找材料，AUROC % | 86.265 | 86.359 |
| 自主找材料，AUROC % | 86.402 | 86.385 |

各轮均让提供方自行判读时，四条原始路径的概率、改动量、类别和请求记录全部通过逐项还原检查。固定自动判读后，换材料为 +0.280 个百分点，改对 5、改错 3，精确 p 为 0.727。固定自主判读后为 +0.053，改对 1、改错 0，精确 p 为 1。将两种顺序等权平均，材料占 +0.166 [−0.323, 0.702]，判读占 +0.330 [−0.149, 0.838]。交互为 −0.227，已分摊到前两项，不能再加。这里的同时区间覆盖 4 个条件下的 6 个分量，主块长为 8。

首轮自主材料交给自动组有两篇不含其要求的词，反向有一篇。主结果遇到这种情况沿用原预测。将未出现的词按频率零交付，材料贡献为 +0.200 [−0.280, 0.749]。单看第一轮，默认处理的材料贡献 +0.195 [−0.216, 0.671]。材料与判读交叉后的结果比按记录差异分组更接近要验证的问题。+0.496 不足以说明换材料本身产生了相同量级的增益。详见 `diagnosis/switchreader/initial/cal` 和 `diagnosis/contrast/switchreader/held`。

### 把外部读数与常规字段可解释的部分分开

```bash
bash run.sh value_knownpart.py
bash run.sh value_knowncheck.py cal
bash run.sh value_family.py knowncheck readings a_open_issued,strict,a_open_virtual,a_open_simulation,a_open_imputed,a_open_virtual_hit,a_open_unexpected,a_open_innovation,a_open_deleted,a_open_refitted,m_open_issued a_open_unexpected,strict,routine,m_open_unexpected,a_open_simulation a_open_innovation,strict,routine,m_open_innovation,a_open_simulation a_open_refitted,strict,routine,m_open_refitted,a_open_simulation a_even_issued,strict,a_open_virtual,a_open_simulation,a_open_imputed,a_even_virtual_hit,a_even_unexpected,a_even_innovation,a_even_deleted,a_even_refitted,m_even_issued a_even_unexpected,strict,routine,m_even_unexpected,a_open_simulation a_even_innovation,strict,routine,m_even_innovation,a_open_simulation a_even_refitted,strict,routine,m_even_refitted,a_open_simulation
```

固定共同前置的强自动检索和第一轮 165 个时点，单独检查这一步的消息增量。输入严格对齐已购常规背景两路原字段，包括天气任务的 GFS 18 时、NAM 12 时预报和对应的金融、医疗常规字段。取早期响应相对原概率的残差，以常规字段的历史秩特征做岭回归。按此前相同的每 16 个时点一批顺序学习，拟合样本的结局时间早于每批开始。已学习的投影只看当前常规信息即可估计每个查询会带来的读数。实际观测与估计值之差表示尚未预见的部分。无追加搜索时不给命中情况、不看搜索结果，历史问题可以继续用。将当前全部观测替换为空，三个无追加检索组的修正量逐项相等。缺测时不允许依靠常规字段冒充外部返回。每个时点只读取已预约问题对应的材料。

拟合期内用横跨全部候选的历史滚动读数作诊断，相对恒为零的残差预测，常规字段在纽约、旧金山、休斯敦把均方误差分别降低约 12.2%、12.4%、12.1%，标普与日经约 2.0%、2.1%，阳性率任务反而增加约 5%。多个候选可能来自同一日期，不能把候选读数当独立样本。死亡率为负对照，无检索动作。

| 第一轮七项训练校准宏 F1 % | 自主 | 同时点自动 | 等量自主 | 等量自动 |
|---|---:|---:|---:|---:|
| 仅共同前置，444 次 | 77.242 | 77.242 | 77.242 | 77.242 |
| 无追加，按预计读数重新学习 | 77.407 | 77.361 | 77.407 | 77.361 |
| 实际追加，原规则 | 77.981 | 77.411 | 77.845 | 77.447 |
| 仅用未预见部分，原有系数 | 77.910 | 77.417 | 77.795 | 77.363 |
| 仅用未预见部分，重新学习 | 77.880 | 77.408 | 77.764 | 77.315 |
| 重新学习未预见部分，再加回预计部分 | 77.978 | 77.406 | 77.819 | 77.412 |

未追加搜索的两组在对齐交付量前后完全相同。第一轮按实际返回，自主新增的 165 次中 27 次未返回，43 次有返回未修改，95 次改概率。对不追加、按预计读数重新学习的自主对照为 +0.574 个百分点，块长 8 同时区间 [−0.166, 1.451]，多数票 10 对 3 错，精确 p 为 0.092。等量且只用未预见部分重新学习后，自主对自动 +0.450 [−0.145, 1.291]，5 对 1 错，p 为 0.219。这些差值针对具体的常规信息估计器，并不能证明对任意估计器都存在独立新事实。重训未超过原先的 77.981%。输出对应 `diagnosis/knownpart` 和 `diagnosis/contrast/knowncheck/readings`。没有修改先前预测。

### 用未搜索的历史反事实训练是否值得发起请求

```bash
bash run.sh value_extraorder.py cal
bash run.sh value_extraaccount.py cal
bash run.sh value_family.py extraaccount services both,routine,strict,deployed,initial,statistical,automatic,both_override,constant,old,shifted,paired,refit,subject,term,literal automatic,strict,no_stop_auto,automatic_override program_panel_both,program_panel_subject,program_panel_term,program_panel_automatic program_panel_subject,program_panel_automatic program_panel_term,program_panel_automatic program_direct_both,program_direct_automatic program_origin_both,program_origin_initial program_reword_both,program_reword_literal program_credits_both,program_credits_old,program_credits_shifted auto_panel_both,auto_panel_subject,auto_panel_term,auto_panel_automatic auto_panel_subject,auto_panel_automatic auto_panel_term,auto_panel_automatic auto_direct_both,auto_direct_automatic auto_origin_both,auto_origin_initial auto_reword_both,auto_reword_literal auto_credits_both,auto_credits_old,auto_credits_shifted
bash run.sh value_extraeffects.py
```

先在已经结算的前向记录里，对同一问题、同一批日期分别估计付费搜索相对保留原判、相对用常规字段模拟回答的概率收益和类别净收益。两项同时有正价值才能出价。先按历史日期求和，严禁事后逐日挑获胜动作。两种比较取较小值，再按原来的局部与全局一致性规则决定要不要搜。9B 初次选题和按历史误差线索修订的选题均可竞价。冻结 `orders.json` 后才给已指派的动作交付对应记录。材料读取沿用原先的规则。每个策略均给全部 1,067 个时点生成结果。在 42 个没有候选动作的负对照时点，强制搜索也不产生请求。

| 共同前置后再做一次决定 | 追加数 | 未返回 | 返回后保留 | 改概率 | 七项宏 F1 % | AUROC % |
|---|---:|---:|---:|---:|---:|---:|
| 已有自主 | 165 | 27 | 43 | 95 | 77.981 | 86.405 |
| 同一题库，原有出价 | 186 | 30 | 50 | 106 | 77.968 | 86.398 |
| 新出价，自主 | 196 | 49 | 51 | 96 | 77.629 | 86.328 |
| 新出价，自动 | 235 | 93 | 22 | 120 | 76.103 | 86.077 |
| 新出价，有候选就查 | 1,025 | 302 | 274 | 449 | 77.643 | 86.356 |
| 新出价，自主但不拒绝有效读数 | 196 | 49 | 0 | 147 | 77.614 | 86.359 |

新出价的自主组 77.629% ± 0.662%，相对本轮自由自动 +1.526 个百分点，校正区间 [0.070, 3.370]。对旧强自动仅 +0.387 [−0.421, 1.390]，对已有自主 −0.352 [−0.855, 0.071]。自动组在此次改动下也有明显退化，不能作为唯一对照。旧方法继续保留。

双方直接匹配时要求同日、同服务和同交付量。采用自主日期，双方各读 32 篇和 1,414 条讨论及 189 个行情记录，宏 F1 为 77.384% 和 76.677%，差 +0.707 [−0.585, 2.448]，改对 11、改错 3，精确 p 为 0.057。采用自动日期，各读 59 篇和 1,154 条讨论，宏 F1 为 76.989% 和 76.074%，差 +0.916 [−0.603, 2.767]，改对 12、改错 4，p 为 0.077。三种子差值均为正。仅在另一组加入错位历史反馈的三方预算对照中有五个时点的整段行情统计量长度不同。该对照对每一方都不给这份不可截短的统计量，日期和费用保留，原始交付组不变。

按四组共同收到的最小数量重新匹配，使用机械主题或 9B 主题，分别配合统计相关词或可选择 9B 改写。下表是各组宏 F1 百分数和平均两种替换顺序得到的差值。改写为候选，不强制每次执行。按每个时钟同步抽样，校正范围是本分解的 12 个分量。

| 谁选日期 | 机械主题与相关词 | 机械主题与改写 | 9B 主题与相关词 | 9B 主题与改写 | 主题贡献及区间 | 改写贡献及区间 |
|---|---:|---:|---:|---:|---:|---:|
| 自主 | 76.693 | 76.747 | 76.881 | 77.121 | +0.281 [−0.571, 1.476] | +0.147 [−0.360, 0.729] |
| 自动 | 76.106 | 76.677 | 76.542 | 76.989 | +0.374 [−0.442, 1.462] | +0.509 [−0.262, 1.345] |

对照改为用原题直搜，两套时点下的改写差值分别为 0、−0.102。与只准使用初版 9B 选题相比，允许修订题目参加竞价，两套时点等量后的宏 F1 差值均为 0。新选题与修订旧题是两种干预，不能将正的主题差值归因于自进化。结果和请求量在 `diagnosis/knownpart/extraorder/cal`，主比较在 `diagnosis/contrast/extraaccount/services`。

### 指定来源并改写后究竟有没有增量

```bash
bash run.sh value_tworeceipts.py address cal
bash run.sh value_family.py twoaddress decomposition open_aa,routine,strict,open_mm,open_am,open_ma,open_oa,open_an,open_aa_unique open_an,routine,strict,open_mn,open_on open_aa_unique,open_mm_unique even_aa,routine,strict,even_mm,even_am,even_ma,even_oa,even_an,even_aa_unique even_an,routine,strict,even_mn,even_on even_aa_unique,even_mm_unique open_aa,open_ar,open_ax,open_au,even_aa
bash run.sh value_packetcredit.py address
bash run.sh value_switchreader.py address cal
bash run.sh value_family.py switchaddress held aa_aa,routine,strict,mm_mm,mm_aa,mm_aa_zero,aa_mm,am_aa,ma_aa,aa_am,aa_ma aa_mm,mm_mm aa_mm_zero,mm_mm mm_aa,mm_mm one_aa,one_mm,one_ma,one_ma_zero,one_am,strict one_am,one_mm one_am_zero,one_mm one_ma,one_mm
bash run.sh value_switchcredit.py address
```

基于先前学习的历史收益，对 9B 选定来源并改词的方式，用两种读法重放。能明确读出的原文立场和给定常规概率后的条件更新，在固定常规、强自动、第一轮自主的基础上均未安排第二轮自主查询。训练可出价的 55 个位置里没有一个属于主动修订组。零检索不等价于所有候选都成功查询后被拒绝。结果如下，统计单元是同一批 1,067 个训练校准时点。

| 条件更新，以第一轮自主为起点 | 追加请求 | 未命中 | 命中但无明确立场 | 有立场但拒绝 | 改概率 | 至少一种子改类 | 七项宏 F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 可不查，自主 | 0 | 0 | 0 | 0 | 0 | 0 | 77.981 |
| 同日自动 | 0 | 0 | 0 | 0 | 0 | 0 | 77.981 |
| 自由自动 | 195 | 30 | 49 | 9 | 107 | 8 | 77.893 |
| 要求可以改变类别时必查，自主 | 364 | 62 | 167 | 78 | 57 | 3 | 77.897 |

同日等量两步比较退化为第一步。第一轮自主对自动为 77.845% 对 77.447%，差 +0.397 个百分点，按本比较族校正的时间块区间 [−0.172, 1.159]，改对 5、改错 1，精确 p 为 0.219。依次固定双方读者交换材料，材料分量均值 +0.195 [−0.216, 0.671]，判读分量均值 +0.202 [−0.229, 0.668]。既无第二步增量，也无法把上述差值全部归功于选材。未取得新的通过结果。训练后段生成了首轮 livecheck 和 contentscope 的预测，未读其答案。

### 公司公告正文及可用时间

```bash
bash run.sh value_issuertext.py --fetch
bash run.sh value_issuertext.py
```

2019 至 2021 年，按自然年公告日计，共收集苹果、微软、亚马逊、Facebook、Alphabet 各 12 份季度业绩稿。只作稀疏事件的来源与时间验证。名单在 [2017 年的一篇市场报道](https://www.investing.com/analysis/tech-stocks-bounce-back%2C-help-wall-st.-indexes-reach-new-highs-200195012) 已共同出现，无法代表指数成分。原网址和内容摘要值见 value_issuerlinks.py。公告版本保存在本地。网络文件若改变，需提供清单对应字节才能复现。此次使用 pypdf 6.12.1 与 Beautiful Soup 4.15.0。网站正文只取新闻稿节点，PDF 提取全部可读页。36 份 PDF 共 431 页，含三个只有空格的尾页，另有 24 份网页。标准化文本合计 1,414,696 个字符。保留公告原表格数字和声明，尚未核实每一个财务数字或原表的结构。对照 [8-K 受理索引](https://huggingface.co/datasets/ZipLime/sec-8k-events) 固定版本，只接受同一公司、印刷日期一致、非估计且未经修订的唯一 2.02 记录。公告的可用时刻取受理后一小时和美东次日零点中的较晚者，严格早于查询截止时刻。现代网站留存的同日历史稿没有同期网页快照证明。按财年选取易错，微软的起止稿为 2019 财年第二季、2022 财年第一季。

60 份公告只对应 39 个自然发布日。按标普已配对的拟合、校准、尾段时钟，最近 24 小时覆盖依次为 23/383、6/148、6/149，最近七天为 60/383、20/148、15/149。时间覆盖不代表内容相关。未把发布数当作盈利超预期，也未计入已完成的消融。原始资料与结局文件均不上传。

### 检查事实陈述中出现的产品或时段

上节的提问和阅读入口在“从文章里的陈述学习增量”。每个非负对照任务提两个问题。带真实误差的初次提议合计 12 条，通过陈述校验并写出可执行词 6 条。另有 2 条写死星期、1 条引用具体年份、1 条带固定百分比、1 条超出字数、1 条在写词时选择放弃。把有格式或适用性问题的拒绝与学会不查分开。

拟合段中，纽约和旧金山各有一条问及 GFS 18Z 的陈述。对自主撰写的词，纽约 234 次命中，84 次给出肯定或否定，只有 1 次的材料出现两个完整标识。旧金山为 213 次、45 次、2 次。这个诊断只允许发布者、标题、实际可见正文中的词作证。提问词和系统附的时间不算。没有字面匹配不证明陈述一定错，别名、转述和格式差异可能漏掉。反过来，两个标识都出现也不能证明内容正确。针对训练期这一现象，预先保留一个限制性同样本对照，要求英文首字母缩写和含数字的代号必须能在材料中逐个找到。无此类标识时规则不干预。此组只作机制核查。

```bash
bash run.sh value_factscope.py fit
bash run.sh value_factscope.py cal
for stage in fit cal; do
  for arm in factual placebo; do
    bash ../event_replay7/ready_gpu.sh 1 3
    CUDA_VISIBLE_DEVICES=3 bash run.sh value_factfinder.py "$stage" "$arm" delete --physical=1
  done
done
bash run.sh value_factedit.py cal
bash run.sh value_family.py factedit attribution routine_autonomous_offered,routine,routine_auto_offered,routine_statistical_offered,routine_autonomous_removed,routine_autonomous_necessary,routine_autonomous_pinned routine_fixed_offered,routine,routine_fixed_removed,routine_fixed_necessary,routine_fixed_pinned routine_autonomous_even_compose,routine_autonomous_even_raw,routine_autonomous_even_history routine_autonomous_raw_compose,routine_autonomous_raw_raw,routine_autonomous_raw_history routine_fixed_even_compose,routine_fixed_even_raw,routine_fixed_even_history routine_fixed_raw_compose,routine_fixed_raw_raw,routine_fixed_raw_history strict_autonomous_offered,strict,strict_auto_offered,strict_statistical_offered,strict_autonomous_removed,strict_autonomous_necessary,strict_autonomous_pinned strict_fixed_offered,strict,strict_fixed_removed,strict_fixed_necessary,strict_fixed_pinned strict_autonomous_even_compose,strict_autonomous_even_raw,strict_autonomous_even_history strict_autonomous_raw_compose,strict_autonomous_raw_raw,strict_autonomous_raw_history strict_fixed_even_compose,strict_fixed_even_raw,strict_fixed_even_history strict_fixed_raw_compose,strict_fixed_raw_raw,strict_fixed_raw_history event_autonomous_offered,event,event_auto_offered,event_statistical_offered,event_autonomous_removed,event_autonomous_necessary,event_autonomous_pinned event_fixed_offered,event,event_fixed_removed,event_fixed_necessary,event_fixed_pinned event_autonomous_even_compose,event_autonomous_even_raw,event_autonomous_even_history event_autonomous_raw_compose,event_autonomous_raw_raw,event_autonomous_raw_history event_fixed_even_compose,event_fixed_even_raw,event_fixed_even_history event_fixed_raw_compose,event_fixed_raw_raw,event_fixed_raw_history
```

删去命中片段组保留同一陈述、时刻、发布者、标题以及最多 1,500 字符窗口内的其余正文。它测命中片段的作用，不能当作去掉整篇文章。必要片段组进一步要求删去后从明确变为不确定或转向。所有组都固定原来完整读数所学的规则。措辞对照用同一陈述、同样的请求时点、同一预测器，把读到的内容换为原题或历史词对应的材料。自然交付保留单边失败，配平组只有三方都收到材料时才各交一段正文。仍计全部预约和全部预测时点。无合格词、未返回及交付后不改变预测可由逐行记录区分。强制查询属于诊断。

### 每个截止时刻实际可见的正文片段

```bash
for stage in early fit cal; do
  bash run.sh value_fragmentindex.py "$stage"
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_fragmentindex.py "$stage" --physical=0
done
```

把原先只有词法索引的短正文和额外核验的公司公告置于同一时间过滤规则下，对每个任务仅使用其可见集合。原始材料沿用更严格的任务可见性和版次，增加的公告按受理与发布日期复核后的时刻、最长 14 天在所有任务可查，保留全文及命中偏移。每段上限 64 个词与 680 个字符。向量输入仅含正文，去重使用逐条实际输入，不用标题或检索来源代替正文。冻结的 Qwen3-Embedding-0.6B 与之前的缓存共用，单条向量不读取同批其他样本的分布。负对照不训练或筛选。计时与固定参数在 vectors/dated_fragments_*.json。

### 用真实历史片段示范选题并固定判读规则

对相同预测目标，按早期常规概率的接近程度给结局相反的例子配对加权。先在各文内平均不同片段，再在同类材料内按文章平均，一个时点不因转载或篇幅长而获得额外的监督权重。将过去历史分为前后两段，只有材料含义的差别在两段同向，才为两种情况各取至多两个原文例子。用另一段的差异方向对本段示例排序。示例只用于最早一段训练，不用它们给方法评分。示例不足时允许没有例子。模型可自由改换主题、生成新词或放弃，不根据任务名限定搜索动作。

```bash
for stage in early fit cal; do
  bash run.sh value_meaningbank.py "$stage"
done
bash run.sh value_exemplars.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_exemplars.py write --physical=0
bash run.sh value_exemplars.py seal
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_meaningterms.py embed --physical=0
bash run.sh value_meaningterms.py fit
bash run.sh value_bodyresponse.py
```

以真实示例及其结果、错位反馈、相同例子去掉结果提示、无例子分别提问。自动检索可用原题、类别提示、真实示例、直接采用历史含义差异向量四类动作。旧反馈与当前时刻的正文分离，索引执行时返回一段余弦最接近的正文，时间只用于资格与同分排序。押注之前不交付命中信息。

判读规则仅从自动对照历史上取回的片段学习。先减去由常规预测能解释的均值，利用剩余文本向量拟合有正则的单步多项逻辑回归近似。所有待比方案对同一时点同一片段必须给出相同的原始概率修正，禁止把排名、题目、作者或分组交给判读器。每个时点的不同响应均分权重，空响应不更新。参数只使用当前批次前已结算的历史，三种子的标签只记一次。幅度上限、初始历史占比、批次宽度和最低历史量继承原来的预设。真实提问还将与相同材料量的自动方案及直接复用示例对比。保留或放弃的政策差异单独比较。

### 指定陈述的实际效果

两条 GFS 18Z 问题在校准段共 134 次候选命中，44 次给出明确判断，材料都没有同时出现两个标识。核对实际预约可见，首轮自主后，纽约为此安排 36 次查询，12 次立场明确，6 次改概率，1 个时点至少一种子改类。旧金山的 97 次查询全部针对另一个问题，即地方预报讨论是否表达了更强的降雨信心。这个问题没有必须逐字匹配的缩写。不要把 44 次离线候选判断计为 44 次已执行的决策。

| 七任务 1,067 个校准时点 | 末次请求 | 命中 | 过于含糊 | 有立场后拒绝 | 改概率 | 有种子改类 | 宏 F1 % | AUROC % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 固定常规 | 0 | 0 | 0 | 0 | 0 | 0 | 75.812 | 85.493 |
| 固定常规后查核陈述 | 138 | 138 | 71 | 10 | 57 | 4 | 75.613 | 85.471 |
| 强自动 | 0 | 0 | 0 | 0 | 0 | 0 | 77.242 | 86.229 |
| 首轮自主 | 0 | 0 | 0 | 0 | 0 | 0 | 77.981 | 86.405 |
| 首轮自主，末次同日自动 | 133 | 105 | 57 | 11 | 37 | 4 | 77.924 | 86.408 |
| 首轮自主，末次自主核验 | 133 | 133 | 70 | 6 | 57 | 4 | 77.739 | 86.387 |

末次自主为 77.739% ± 0.661%，相对不追加 −0.242 个百分点，七项等权宏 F1 的组内校正区间 [−0.737, 0]，多数票改对 0 次、改错 4 次，精确 p 为 0.125。相对末次同日自动 −0.185 [−0.702, 0.326]，改对 0、改错 5，p 为 0.0625。三种子分别退化。用不显示反馈的旧问题在相同位置重放为 78.147%，但仅发起 97 次追加，其余位置无对应可执行词，不能直接作为学习有效的证据。

在两轮都有自动对照且严格配平交付量后，双方各 742 次调用，首轮各收到 53 篇和 2,131 条讨论，第二轮各得 105 段。两轮自主 77.667% ± 0.542%，两轮自动 77.412% ± 0.572%，差 +0.255 [−0.465, 1.103]，净多对 1 次，精确 p 为 1。按两次替换顺序平均，第一轮贡献 +0.363，第二轮贡献 −0.108，其中第二轮在收到不同文章的时点贡献 −0.133 [−0.547, 0.175]。去重后两轮自主 77.730%。本轮无法取代原有方案。

### 对已查结果作反馈并主动修改问题

```bash
bash run.sh value_searchrevision.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_searchrevision.py revise --physical=0
bash run.sh value_searchrevision.py inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_searchrevision.py keyword --physical=0
bash run.sh value_searchrevision.py lock
# 随后按下文 value_keywordclean.py record 进入正式动作处理
```

第一轮按常规概率重叠程度对历史举例加权，实际来自短期天气公报、危险天气展望、公司业绩新闻稿、新闻、央行发布和流感周报。没有为某个任务手工指定来源。自动统计关联也曾把流感周报关联到市场涨跌。这个关联存在明显混杂风险，只当作供模型判断是否应忽略的候选。不给它作机制解释。

用拟合段前 2/5 里已结束的历史做练习，按先后每 16 个时点更新，训练批首还有 16 个时点用作起始历史。三个天气任务分别获得 76 个可反馈时点，两个指数各 44 个，流感阳性率只有 3 个。最后一项只作流程验证，不能据此单独筛选方法。反馈给到上一轮的问题、命中数、最近两条不同的实际返回、累计概率收益、净纠错和同样本自动动作平均收益。可以改换主题，保留原题，或不查。两种反馈对照分别去掉收益说明，或在全部已经结算的练习样本中错开当日结局与查询，再按错位结局计算收益。然后独立决定是否将原题和修订后的问题改成新一组检索词。应用前完整冻结题库。自动方法与自主方法都可选择不查。

对后续拟合时点，按自动组实际不同的返回文本等权学习，使用同一个读后取舍规则。对提高、降低常规首选概率，分别要求历史概率误差改善且净纠错非负。不通过时包括自主策略在内全部保留原预测。再把拒绝后的零收益记入事前决策。给自动方法同分优先权。主要检验给强自动前置增加一次选择时，允许自主题目参加竞争相对仅提供自动动作的收益。既要看各自决定，也看同日同量的自动替换组，以及只给元数据的对照。所有预算不足、拒绝和检索缺失保留在分母，绝不丢掉难例。

### 改写搜索词能否独立改善同一问题

命令 `value_factedit.py cal` 在原费用和接收方上交换正文。用 `value_factfinder.py` 的删除标记只去掉命中的文字，保留发布时间、发布者、标题、问题、周围文字，不把它误称为全正文遮蔽。133 次末轮查询有 63 次给出明确立场，删除后仍有 54 次。原来有立场而删除后消失或变号的只有 20 次。原判断有 57 次实际修改概率。若只准这 20 次过关，最后改概率 15 次，宏 F1 恢复到 77.981%，与不再查询一致。完整输出比删命中段低 0.179 个百分点，组内校正区间 [−0.622, 0.147]。因此此前的失败不能解释成正文确实带来稳定增益。

固定问题、判断器、费用、同日交付和事前决策，133 次付费中 62 次三种搜法均返回材料，其余 71 次统一保留原预测，全体 1,067 时点保留计分。9B 写词 77.803%，原问题直搜 77.958%，统计词 77.667%。写词对二者分别为 −0.155 [−0.549, 0] 和 +0.136 [−0.096, 0.464] 个百分点，改对改错分别为 0 比 2 和 3 比 1。区间为相同日历时间块、组内多比较校正。仍缺乏独立贡献证据。

### 正文检索与取舍的配对设计

本节接续修题和写词的命令。保留原始问句和回答文件，完成 `value_searchrevision.py lock` 后进入本节。首次启动 prepare 时入口缺少 RUNS 导入，补全后从 prepare 继续，无需重做任何语言模型推理。新增命令入口测试。

本轮改题有 16 条新问题、3 条保留、1 条因为出现日期式表达而被拒绝。各版本共 140 个写词位置，两个没有可写的上游题目，96 个不同提示的输出对应剩下的 138 个位置。它们均在词组前重复了 KEEP。单独的 KEEP 一律沿用原题，带后缀的 KEEP 从检索输入删除这个指令字，再验长度与可用性。137 组通过，盲对照的 1 组超过 10 个词，沿用原题。检索前完成处理。不新增模型调用。为起始与修订题都保留去通用停用词的机械压缩对照。

```bash
bash run.sh value_keywordclean.py record
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_keywordclean.py embed --physical=0
bash run.sh value_keywordclean.py fit
bash run.sh value_bodypolicy.py
bash run.sh value_bodyorders.py cal
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_bodyheader.py fit --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_fragmentindex.py cal --physical=0
bash run.sh value_meaningbank.py cal
bash run.sh value_meaningterms.py cal
bash run.sh value_keywordclean.py cal
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_bodyheader.py cal --physical=0
bash run.sh value_bodytrade.py cal
bash run.sh value_bodyfactor.py
bash run.sh value_family.py bodytrade readers routine_both,routine,routine_machine,routine_paired,routine_both_header,routine_both_trained_header,routine_both_use,routine_agent routine_agent,routine,routine_matched,routine_machine,routine_forced,routine_agent_use,routine_agent_header,routine_agent_trained_header,routine_plain routine_forced,routine_robot routine_machine,routine,routine_opportunity strict_both,strict,strict_machine,strict_paired,strict_both_header,strict_both_trained_header,strict_both_use,strict_agent strict_agent,strict,strict_matched,strict_machine,strict_forced,strict_agent_use,strict_agent_header,strict_agent_trained_header,strict_plain strict_forced,strict_robot strict_machine,strict,strict_opportunity event_both,event,event_machine,event_paired,event_both_header,event_both_trained_header,event_both_use,event_agent event_agent,event,event_matched,event_machine,event_forced,event_agent_use,event_agent_header,event_agent_trained_header,event_plain event_forced,event_robot event_machine,event,event_opportunity
bash run.sh value_family.py bodytrade terms strict_machine_purchase_revised_words_common,strict_machine_purchase_revised_common,strict_machine_purchase_initial_words_common,strict_machine_purchase_initial_common strict_machine_purchase_revised_common,strict_machine_purchase_initial_common strict_machine_purchase_initial_words_common,strict_machine_purchase_initial_common strict_machine_lexical_updated_common,strict_machine_lexical_updated_bag_common strict_machine_lexical_old_common,strict_machine_lexical_old_bag_common strict_machine_feedback_scored_common,strict_machine_feedback_unlabelled_common,strict_machine_feedback_misleading_common strict_machine_background_example_common,strict_machine_background_no_example_common,strict_machine_background_no_sign_common,strict_machine_background_shuffled_common strict_agent_purchase_revised_words_common,strict_agent_purchase_revised_common,strict_agent_purchase_initial_words_common,strict_agent_purchase_initial_common strict_agent_purchase_revised_common,strict_agent_purchase_initial_common strict_agent_purchase_initial_words_common,strict_agent_purchase_initial_common strict_agent_lexical_updated_common,strict_agent_lexical_updated_bag_common strict_agent_lexical_old_common,strict_agent_lexical_old_bag_common strict_agent_feedback_scored_common,strict_agent_feedback_unlabelled_common,strict_agent_feedback_misleading_common strict_agent_background_example_common,strict_agent_background_no_example_common,strict_agent_background_no_sign_common,strict_agent_background_shuffled_common routine_machine_purchase_revised_words_common,routine_machine_purchase_revised_common,routine_machine_purchase_initial_words_common,routine_machine_purchase_initial_common routine_machine_purchase_revised_common,routine_machine_purchase_initial_common routine_machine_purchase_initial_words_common,routine_machine_purchase_initial_common routine_machine_lexical_updated_common,routine_machine_lexical_updated_bag_common routine_machine_lexical_old_common,routine_machine_lexical_old_bag_common routine_machine_feedback_scored_common,routine_machine_feedback_unlabelled_common,routine_machine_feedback_misleading_common routine_machine_background_example_common,routine_machine_background_no_example_common,routine_machine_background_no_sign_common,routine_machine_background_shuffled_common routine_agent_purchase_revised_words_common,routine_agent_purchase_revised_common,routine_agent_purchase_initial_words_common,routine_agent_purchase_initial_common routine_agent_purchase_revised_common,routine_agent_purchase_initial_common routine_agent_purchase_initial_words_common,routine_agent_purchase_initial_common routine_agent_lexical_updated_common,routine_agent_lexical_updated_bag_common routine_agent_lexical_old_common,routine_agent_lexical_old_bag_common routine_agent_feedback_scored_common,routine_agent_feedback_unlabelled_common,routine_agent_feedback_misleading_common routine_agent_background_example_common,routine_agent_background_no_example_common,routine_agent_background_no_sign_common,routine_agent_background_shuffled_common event_machine_purchase_revised_words_common,event_machine_purchase_revised_common,event_machine_purchase_initial_words_common,event_machine_purchase_initial_common event_machine_purchase_revised_common,event_machine_purchase_initial_common event_machine_purchase_initial_words_common,event_machine_purchase_initial_common event_machine_lexical_updated_common,event_machine_lexical_updated_bag_common event_machine_lexical_old_common,event_machine_lexical_old_bag_common event_machine_feedback_scored_common,event_machine_feedback_unlabelled_common,event_machine_feedback_misleading_common event_machine_background_example_common,event_machine_background_no_example_common,event_machine_background_no_sign_common,event_machine_background_shuffled_common event_agent_purchase_revised_words_common,event_agent_purchase_revised_common,event_agent_purchase_initial_words_common,event_agent_purchase_initial_common event_agent_purchase_revised_common,event_agent_purchase_initial_common event_agent_purchase_initial_words_common,event_agent_purchase_initial_common event_agent_lexical_updated_common,event_agent_lexical_updated_bag_common event_agent_lexical_old_common,event_agent_lexical_old_bag_common event_agent_feedback_scored_common,event_agent_feedback_unlabelled_common,event_agent_feedback_misleading_common event_agent_background_example_common,event_agent_background_no_example_common,event_agent_background_no_sign_common,event_agent_background_shuffled_common
```

主对比在强自动作为共同起点时，允许自主问题参与的策略与只准自动问题的策略分别自行判断是否搜索。另在完全相同的时点把问题换成自动问题，要求同时间、同预算、同命中量。自主策略可回退，无论是否出手均保留原分母。分别关掉读后拒绝、只给时间发布者和标题、用这些元数据重新训练阅读器检验正文的必要性。强制组限于允许的修正范围内有可能影响决策的日期。常规和首轮自主起点是敏感性分析。

在自主和自动分别确定的日期与预测目标上，调换有无收益反馈修订和有无独立写词四种组合。修订效应取两种写法下的修订前后差均值，写词效应取修订前后两种题目的写词前后差均值。两者之和等于联合改变的总差。共同可执行版本在任一写法缺失时全组都不花费，另报各自如实执行时的结果。即使不花费也保留原预测参加评分。检验反馈还要比较隐藏或错配历史收益，检验写词还要比较机械压缩。训练时的题库、示例、反馈和写词共享给全部时点，当前试验不等价于每预测一步实时上网。

如需复现上文指定陈述交换实验，应先完成 factual 及 placebo 的 read、delete，再作以下配对。若已有完成标记仅核对，不再次推理。

```bash
bash run.sh value_factedit.py cal
bash run.sh value_family.py factedit attribution routine_autonomous_offered,routine,routine_auto_offered,routine_statistical_offered,routine_autonomous_removed,routine_autonomous_necessary,routine_autonomous_pinned routine_fixed_offered,routine,routine_fixed_removed,routine_fixed_necessary,routine_fixed_pinned routine_autonomous_even_compose,routine_autonomous_even_raw,routine_autonomous_even_history routine_autonomous_raw_compose,routine_autonomous_raw_raw,routine_autonomous_raw_history routine_fixed_even_compose,routine_fixed_even_raw,routine_fixed_even_history routine_fixed_raw_compose,routine_fixed_raw_raw,routine_fixed_raw_history strict_autonomous_offered,strict,strict_auto_offered,strict_statistical_offered,strict_autonomous_removed,strict_autonomous_necessary,strict_autonomous_pinned strict_fixed_offered,strict,strict_fixed_removed,strict_fixed_necessary,strict_fixed_pinned strict_autonomous_even_compose,strict_autonomous_even_raw,strict_autonomous_even_history strict_autonomous_raw_compose,strict_autonomous_raw_raw,strict_autonomous_raw_history strict_fixed_even_compose,strict_fixed_even_raw,strict_fixed_even_history strict_fixed_raw_compose,strict_fixed_raw_raw,strict_fixed_raw_history event_autonomous_offered,event,event_auto_offered,event_statistical_offered,event_autonomous_removed,event_autonomous_necessary,event_autonomous_pinned event_fixed_offered,event,event_fixed_removed,event_fixed_necessary,event_fixed_pinned event_autonomous_even_compose,event_autonomous_even_raw,event_autonomous_even_history event_autonomous_raw_compose,event_autonomous_raw_raw,event_autonomous_raw_history event_fixed_even_compose,event_fixed_even_raw,event_fixed_even_history event_fixed_raw_compose,event_fixed_raw_raw,event_fixed_raw_history
```

### 读取新正文的实际增量

检索库在校准段有 542,327 个位置、235,691 段去重正文。9B 只负责提出与调整查询，响应使用问句不可见的同一阅读器。124 次预约在读到当期返回之前固定，纽约 45、日经 77、流感阳性 2。独立预检时死亡率的本段真实标签只有一类，属于负对照，不提供学习回报。所有统计都在 1,067 个原训练期校准时点上计算，包含没有发出请求的行。表中请求均为在原有起点上的追加，翻类按至少一个种子有变化的时点计数。

| 起点或追加动作 | 请求 | 命中 | 收到未用 | 改概率 | 翻类 | 宏 F1 % | AUROC % | κ % | 平衡准确率 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 固定常规 | 0 | 0 | 0 | 0 | 0 | 75.812 | 85.493 | 见逐项表 | 见逐项表 |
| 共同强自动 | 0 | 0 | 0 | 0 | 0 | 77.242 ± 0.788 | 86.229 | 61.682 | 77.318 |
| 强自动再查自动问题 | 124 | 124 | 61 | 63 | 3 | 77.311 ± 0.799 | 86.230 | 61.856 | 77.426 |
| 两类问题共同竞价 | 124 | 124 | 61 | 63 | 3 | 77.311 ± 0.799 | 86.230 | 61.856 | 77.426 |
| 只开自主问题 | 124 | 124 | 66 | 58 | 1 | 77.281 ± 0.748 | 86.232 | 61.760 | 77.372 |
| 自主问题，关闭搜前拒绝 | 369 | 369 | 311 | 58 | 1 | 77.281 | 86.232 | 61.760 | 77.372 |
| 自主问题，关闭读后拒绝 | 124 | 124 | 0 | 124 | 3 | 77.279 | 86.234 | 61.750 | 77.369 |
| 自主问题，只给时间、发布者、标题 | 124 | 124 | 64 | 60 | 2 | 77.211 | 86.232 | 61.649 | 77.301 |

共同竞价只选 2 次自主问题，122 次自动。相对再查自动问题的差值是 0。纯自主问题比同日同额的自动问题 −0.030 个百分点，组内校正区间 [−0.208, 0.051]，多数票净改对和改错各 0，精确 p 为 1。只取消搜前拒绝多付 245 次，没有增加实际采纳。读后拒绝的点增益 +0.001 [−0.126, 0.116]，正文相对于只保留标题等字段 +0.069 [0, 0.264]。这些比较都不能证明独立提点。

固定自主预约和目标，初题、初题另写词、反馈改题、反馈改题再写词四组宏 F1 都是 77.281%。与初题相比，另外三组分别有 30、27、38 个时点概率不同，分类完全相同。选题修订及另写词的平均边际贡献均为 0，零宽样本重采样区间只表示这批分类没变。与机械压缩后的改题相比另写词 +0.038 [0, 0.216]。在自动决定的目标上则分别为 −0.019 [−0.206, 0.075] 和 +0.011 [0, 0.064]。未过门。不把最好的旧方案当成这一步的得分。

拟合期间，两个市场发出自主查询时选中材料的发布时间中位距离分别为 169、162 小时。校准期 77 次日经查询只选中 35 段不同正文，中位年龄 143 小时。已排除重复预测和运行中断。下一步先让问题决定是否有本次新发布、或虽早已公布但只在本次预测窗口内发生的安排。

### 由修订问题反查真实购买日程

9B 为日经提出日本央行公司债购买日程。按[日本央行货币政策公告目录](https://www.boj.or.jp/en/mopo/mpmdeci/mpr_2020/index.htm)取 2018 年 11 月至 2021 年 12 月 40 份计划和修订文件，排除一份制度条款文件。原始链接、发布日期和摘要见 `value_purchaseschedulelinks.py`。[2020 年 2 月 28 日的一份原文](https://www.boj.or.jp/en/mopo/mpmdeci/mpr_2020/rel200228a.pdf)列出计划拍卖日和执行日。只抽取公司债表，完整原文另存。文件内印字日期与索引日期必须一致，创建及修改日期不能晚于公告日。从公告日东京零点和两个文件时钟的最晚者再延迟 36 小时，严格早于截至时点，仅使用最新一份计划。不能证明当前存档和当时网络版本逐字相同。没有使用实际成交或后来报告的购买结果。

```bash
bash run.sh value_purchaseschedule.py
# 本地已核验文件可用 --offline
```

共 124,135 个提取字符，包括版面空格。127 对日期含重复预告和修订，不能视作独立事件。金融任务每项校准段有 49/148 个预测窗口与计划日重叠，其中 26 次拍卖、23 次执行。按东京自然日计，无精确成交时间。当前公开文件来自实际问题，不能据此把来源准入的效益归给自主搜索。自动组使用同一份扩展资料。

### 只看新增材料或已公告的当期安排

按原时点序列，普通文档需满足上一预测时钟 ≤ 可见时刻 < 本次时钟。对提前公告的计划，取严格早于预测的最新版本，并要求计划日与预测区间有正长度重叠。文本只说安排及日期，不说结果。两个资料库均保留时间过滤，旧库不含日程。全任务使用同一接口，负对照不搜索。主动扩大资料库的想法来自已经看过的训练历史，不能把新老资料库差异当作独立验证。每份新文档对不重复正文段等权平均并归一化，原文由文件编号追溯，标题对照仅有可见时刻、发布者和标题。所有向量复用相同本地 Qwen3-Embedding-0.6B 缓存。下列准备步骤不读答案。

```bash
for period in early fit cal
do
  bash run.sh value_eventclock.py "$period" list
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_eventclock.py "$period" embed --physical=0
  bash run.sh value_eventclock.py "$period" pack
done
```

### 新发布窗口的消融

纽约 1 个、旧金山 8 个校准目标与前一个目标使用相同的原始截止时钟。最初索引假设时钟严格递增，被校验及时阻止。改用非递减检查，两个相同钟点之间没有新增文档。保留所有样本与原时钟。前两段没有重合时钟，沿用最先封存的文件。上文已更新为兼容入口。

```bash
bash run.sh value_dailyoffers.py fit
bash run.sh value_dailyvoice.py
bash run.sh value_dailyorders.py cal
bash run.sh value_dailyoffers.py cal
bash run.sh value_dailytrade.py cal
for test in effects readers terms
do
  bash run.sh value_dailyfactor.py "$test"
done
```

在最早的完整历史上，先用每个时点全部新发布文档等权学习一个共同方向，以随后练习段里自动动作取得的不同文档确定非负尺度与方向拒绝规则，每日总权重不超过一。不用加入的预告训练读者。再用后续已结束的时点计入各个问题的真实收益，给无结果、拒绝和保留原判计零。以强自动做共同起点时，有 72 次预约，其中 14 次自主、58 次自动。日经和标普从历史中没有学出值得采用的正文方向，正式策略没有在这两项下单。

校准期日经的 49 个安排重叠时点，修订问题、初始问题、历史示例和统计对比向量都将 49 份安排排到首位。原任务句只命中 16 次。只用未扩库的新文章，金融任务各有 143/148 个时点有候选，扩库后各为 144/148，48 次计划替代了其他材料。离线命中不能当作实际有预测效用。

| 七项校准，起点相同 | 追加 | 命中 | 收到保留 | 改概率 | 翻类 | 宏 F1 % | AUROC % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原强自动 | 0 | 0 | 0 | 0 | 0 | 77.242 | 86.229 |
| 只加自动问题 | 72 | 71 | 6 | 65 | 3 | 77.114 | 86.230 |
| 增加自主竞价 | 72 | 71 | 6 | 65 | 3 | 77.114 | 86.230 |
| 只加自主问题 | 16 | 15 | 6 | 9 | 3 | 77.114 | 86.229 |
| 自主组换成等额自动 | 16 | 15 | 6 | 9 | 3 | 77.114 | 86.229 |
| 强制查自主问题 | 369 | 360 | 216 | 144 | 5 | 77.022 | 86.234 |
| 强制查自动问题 | 369 | 360 | 216 | 144 | 5 | 76.992 | 86.245 |

自主竞价 77.114% ± 0.897%，对原强自动 −0.128 个百分点，组内校正区间 [−0.477, 0]，多数票改对 0、改错 1，精确 p 为 1。只用自主问题比强制查少付 353 次，+0.093 [0, 0.374]，改对 2、改错 0，p 为 0.5。对同预算自动、删除日程和固定日期后的四格改题写词，差值全为零。拒绝用这轮替换现有方案。

### 查之前，独立评估可用材料的历史信息量

```bash
bash run.sh value_evidencepower.py
for period in early fit
do
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_titleclock.py "$period" --physical=0
done
bash run.sh value_timeeffect.py
bash run.sh value_clockprecision.py
```

只用校准前的历史，每 16 个时点一区间，模型只读本批预测前已结算的标签。在相同的常规概率下，对 182 个任务、资料、读法组合分别测量相对已有信息的残差。数值采用完整历史可见的字段，去掉额外常规数据和事后整理的利率与拍卖表。文字分别比较全部当期正文的平均向量、发布时间加来源加标题、早期固定词表上的词频。它是信息诊断，所有当期文章都有可能被读到，没有单次查询预算。另有 127 个时间、标题字面、可见篇数或上次标题对照。输出按任务、来源编号、读法和时段索引，不能只用发布者合并不同表格。

按时间平分拟合后段，先查是否两半均减少概率误差，且两半宏 F1 都未下降、合计有正增量。文字组合里，休斯敦本地风暴报告的词频和标普新闻的标题加来源时间满足这一描述。休斯敦共 32 个时点有这类报告，只有 12 个时点有多份可交换。标普 154 个时点里 63 个有新闻、36 个有多份。它们是反复筛查后的发现，未独立验证，不表示自动或自主查询有效。纽约降雨与美股波动率也出现了同向误差变化，但不具备可信解释，不能按同一时间出现相关性就将两者联系起来。

| 标普拟合 154 个时点，缺失原样回退 | 前半宏 F1 差 | 后半宏 F1 差 | 全段宏 F1 差 | 全段 AUROC 差 |
|---|---:|---:|---:|---:|
| 新发布的全部新闻，标题时间来源 | +0.873 | +3.995 | +1.928 | +0.600 |
| 只给发布时间和发布者 | +0.290 | +3.368 | +1.384 | +0.840 |
| 只给标题 | −0.015 | +3.654 | +1.357 | +0.250 |
| 全部新发布的正文 | +1.968 | −2.366 | −0.198 | −0.530 |
| 仅给文档数量 | +0.159 | −0.323 | −0.165 | −0.360 |
| 用上次可见的标题代替 | +0.415 | −5.916 | −1.837 | −2.160 |

单位为百分点。宏 F1 使用各段自己的混淆矩阵，不能简单相加。时间字段已解释相当部分差异。控制实验中，重复的同一标题求单精度均值后出现微小差异，按向量总能量标准化时被放大。修复只检查每批更早标题是否有可辨别差异，64 倍单精度机器精度以内的单位向量不合格。没有变异时精确回退。保留原始输出，另用 `headlines/corrected.csv` 和 `precision.csv` 记录更正。只涉及纽约和休斯敦当前或上次标题的 8 个对照共 153 个动作位置。金融、流感及所有初始读法未变。

### 同一天内换掉文章，检查反馈能否改变搜索

仅用校准前的训练数据做诊断。在前段至少有 12 个时点出现多份同类新材料的组合才进入，六个有效任务共 13 组。死亡率只保留为负对照。每 16 个时点更新一次阅读器，只学预测开始前已经结算的日期，每天同来源总权重为 1。统一学完后逐篇应用，另存读全体的结果，保留原预测作为零收益。历史差值只用于生成和审核搜索建议，不解释为可达到的最优收益。

```bash
for phase in early fit
do
  bash run.sh value_articlecontrast.py "$phase"
done
bash run.sh value_contrastfeedback.py
bash run.sh value_presswriter.py plan
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_presswriter.py write --physical=0
bash run.sh value_presswriter.py approve
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_presswriter.py embed --physical=0
```

- 读每篇同日文章的预测损失降幅，减去同一预测时点同来源的平均降幅。标题加发布信息的阅读器再扣除时间和发布方本身对应的中心化差异。只有一篇时，换文章的收益为零。正文阅读器用完整可见分段的平均向量，不读发布时间。两种阅读器都看不到查询文字及查询者身份。
- 在 154 个标普拟合时点里，63 次有至少一篇新报道，36 次有多篇。标题加时间与发布方，逐日均匀随机选一篇的半平方损失累计改善 0.093，直接读全部有 0.474。旧时段按正文和标题向量学到的偏好方向迁移后为 −0.213。读全部的成本更高。早期的自动排序方向没有稳定转移到后续，不能用被采用篇次回答是否提点。
- 训练中先按文本差异给每个日期挑一对文档，再在三个连续时间段分别挑相对作用差异明显的一个日期。只用于训练。保持文档及顺序，正向、遮蔽、互换三组只改变反馈标记。正文跳过相同的公告表头。两个阅读器共 26 组，其中 3 组没有可区别的训练文本，保留 23 组 64 对案例。9B 首轮每种反馈各 21 次提出问题、2 次不搜。三个分支的 63 次出题只有 41 条唯一检索词，不能把出题总数当成独立试验。
- 审计发现最初训练缓存中的一道重复时间检查读取了发布时间向量。同名字段已拆分，在入库时间检查之外，按原始发布时间和目标复查了前段 8,242 与拟合后段 5,505 条任务材料关联。包括不同任务对同一材料的引用，全部早于截止点。保留原训练缓存的版本和内容校验，并在复用前复查实际时间戳。此处不涉及校准或历史尾段的新评分。

### 搜索问题是否真的根据反馈发生变化

```bash
bash run.sh value_pressupdate.py train
for step in revise merge words accept embed
do
  case "$step" in
    revise|words|embed)
      bash ../event_replay7/ready_gpu.sh 0 2
      CUDA_VISIBLE_DEVICES=2 bash run.sh value_pressupdate.py "$step" --physical=0 ;;
    *) bash run.sh value_pressupdate.py "$step" ;;
  esac
done
bash run.sh value_presspolicy.py
bash run.sh value_pressorders.py cal
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_titleclock.py cal --physical=0
bash run.sh value_articlecontrast.py cal
bash run.sh value_pressreader.py cal
bash run.sh value_pressfactor.py components
bash run.sh value_pressfactor.py inference
```

把拟合后段前 2/5 内已结算的同日文档作为新反馈。告诉 9B 旧问题与直接使用预测问题各减少了多少误差、改对多少、同一天内替换新闻有没有收益。它可以放弃、保持或重新出题。改写词不允许改变是否搜索，失败须退回原问题。这里是根据历史表现更新问题和搜索决策，9B 权重不变。真实反馈改动了 23 条旧问题中的 8 条，隐藏反馈改动 7 条，反转反馈改动 6 条。真实分支有 3 次 STOP 和 4 次显式 KEEP。两个因素的四个组合包括两轮问题和对应的关键词，反转与遮蔽不参与正式筛选。改写共 116 个可用返回、22 个无题跳过，格式失败 0。

在较早历史上计算每种资料和阅读方式下，向原首选类别靠近或远离时的有界修正系数。历史中同一天等权平均，最小化多类概率平方损失，系数限制在零到一。读者和修正上限对所有检索者相同。随后 3/5 时段用已结算的逐次收益学习提出请求与否。备选的自动方法有直接用预测问题、按发布时间、从同日对比学习的向量排序。联合策略在自动和自主中选择，保留都不搜。每次最多读一份，额外比较不限制篇数的自动方法。强自动前置、直接用固定常规、先前已有的自主搜索都分别保留。

| 原训练期 1,067 条校准记录 | 七项等权宏 F1，三训练种子均值 ± 样本标准差 | AUROC | 追加查询 | 未命中 | 命中未改 | 改概率的时点 |
|---|---:|---:|---:|---:|---:|---:|
| 固定常规 | 75.812 ± 0.959 | 85.493 | 0 | 0 | 0 | 0 |
| 既有强自动 | 77.242 ± 0.788 | 86.229 | 0 | 0 | 0 | 0 |
| 强自动再做单篇自动检索 | 76.868 ± 0.434 | 86.106 | 133 | 42 | 34 | 57 |
| 强自动再读所选来源全部新材料 | 76.822 ± 0.797 | 86.168 | 144 | 43 | 45 | 56 |
| 强自动后只用自主问题 | 77.046 ± 0.652 | 86.157 | 123 | 41 | 40 | 42 |
| 强自动后联合选择 | 77.120 ± 0.553 | 86.165 | 133 | 42 | 43 | 48 |
| 联合选择仅读发布时间和来源 | 76.272 ± 0.906 | 86.009 | 133 | 42 | 43 | 48 |
| 自主方式对所有可翻转时点强制搜索 | 77.119 ± 0.436 | 86.159 | 367 | 118 | 105 | 144 |

预定 133 次搜索中，92 次采用自主问题，全部在标普。休斯敦和日经另有 31 和 10 次自动检索。相比相同日期和来源的自动单篇，换文档 53 次，43 个时点有概率差异，14 个时点至少一个训练种子分类不同。全样本多数票改对 4、改错 3，精确 McNemar p=1。宏 F1 相对自动单篇 +0.251 个百分点，8 时点配对块区间 [−0.061, +0.663]，本轮 27 个比较校正后 [−0.175, +0.992]。相对直接保留强自动 −0.123 [−0.456, +0.227]，改对 2、改错 8。两个基线不能互换。读取同类全部材料用了 4,101 份，单篇只有 91 份，不作等量消融。拒绝本次替换。

| 同一 133 次预约，所有日期仍计分 | 原始表达 | 改成关键词 |
|---|---:|---:|
| 第一轮选题 | 77.264 | 77.204 |
| 反馈后选题 | 77.135 | 77.065 |

二次选题平均 −0.134 个百分点，关键词改写 −0.065，交互 −0.010，两项合计 −0.199。分解家族的校正区间分别为 [−0.436, +0.057]、[−0.685, +0.382]、[−0.463, +0.456]、[−0.885, +0.272]。最终预约的三个问题在真实、隐藏和反转三种二次反馈下给出逐字相同的查询，改写词也相同，没换掉任何文章。此处的零差异源自选择动作不变。不能把第一轮和第二轮的差值归因于正确使用了回报信号。机器可核验输出在 `trials/pressreader`、`diagnosis/contrast/pressreader/mechanism` 以及 `testimony/semantic/newissues/headlines/within/feedback/learn/reports`。全部属于已被多次查看的训练期探索。

### 同一预报区间的版本差异

前面的同日选文在同一发布方只保留最新版。这里恢复已被取代的版次作为历史比较对象。区域公告和机场预报仍须有已准入的当前版本，最早只向前看 36 小时。要求相同的发布者、类别、地域，旧版的发布时刻、可用时刻均早于新版。按两份文件声明的有效时间分割，只比较重叠部分，去除重复时段。没有完整区间的记录不做区间预测。周期公告另按相邻版本保存，用于文本诊断，不能自动解释成同一个目标的修订。

```bash
for phase in early fit
do
  bash run.sh value_changebank.py "$phase"
done
bash run.sh value_changeprobe.py
for phase in early fit
do
  bash run.sh value_spanreader.py "$phase" plan
done
```

两个阶段恢复的对齐文件分别为 1,682、2,232 对，包含 3,418、6,233 个共同区间。1,047、1,466 对有不同文字。新增和删除的文字以连续 5 词是否出现为依据，两侧各保留 4 词上下文。不同文字不必然对应事实改变。拟合前只用较早阶段确定词表。每 16 个时点按已结算历史拟合共同概率残差，另检验文档大小和发行时间，不把无变化当负向证据。

| 预报区间重叠的区域公告，拟合段各 234 个时点 | 旧版宏 F1 差 | 新版宏 F1 差 | 仅新增文字 | 仅删除文字 | 仅时间 |
|---|---:|---:|---:|---:|---:|
| 纽约 | −0.049 | +0.226 | +1.701 | −1.101 | −0.397 |
| 旧金山 | −3.713 | −1.978 | −2.606 | −1.800 | −1.391 |
| 休斯敦 | −1.989 | −2.040 | −3.501 | −4.466 | −0.052 |

单位为相对固定常规背景的百分点。共检查 120 个任务、公告和表示组合，只有纽约新增部分在两半中都减少了概率损失且宏 F1 不降、全段宏 F1 上升。纽约两半 +0.638、+2.433。筛查不参与独立检验。这一局部信号不足以宣称整体提高。

```bash
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_spanreader.py early read --physical=0
for phase in early fit
do
  bash ../event_replay7/ready_gpu.sh 1 3
  CUDA_VISIBLE_DEVICES=3 bash run.sh value_spanreader.py "$phase" embed --physical=1
done
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_spanparallel.py fit read --physical=1
bash run.sh value_spanparallel.py fit seal
```

相同时段的两版文字均独立判读，不告知问题来源、历史标签、稿件版本或原始预测。9B 判读只针对实际覆盖的时段，按原数据定义处理细雨，保留不确定选项，各类别轮换位置并还原。后段的判读任务先扣除前段完整提示集合，允许在另一张空闲的 3090 用独立缓存同步进行，待两张卡的结果齐全后统一核对。新提示前后两段分别 13,248、21,192 条，另有 714 条跨段复用。用词和正文向量使用本地 Qwen3-Embedding-0.6B，以完全相同文本为缓存键。当前有明确区间的对齐公告只覆盖三个天气任务。其余任务保留原预测，区域适用性必须单列。

### 由自主问题扩充可核验的央行操作资料

9B 在两项金融任务的第一轮提到央行利率决定和政策变化。按这些问题人工核对发行方和原始数据。亚特兰大联储[概率跟踪器](https://www.atlantafed.org/research-and-data/data/market-probability-tracker)的[历史工作簿](https://www.atlantafed.org/-/media/Project/Atlanta/FRBA/Documents/research-and-data/data/market-probability-tracker/mpt_histdata.xlsx)在本次下载中最早为 2023 年 3 月 29 日，晚于本轮金融训练历史，完全排除。纽约联储的[公开接口](https://markets.newyorkfed.org/static/docs/markets-api.html)有操作日、截止时刻、最后更新时间及提交和接受量。不同操作的公开规则参考[逆回购](https://www.newyorkfed.org/markets/rrp_faq)、[国债](https://www.newyorkfed.org/markets/treasury-reinvestments-purchases-faq/archive/treasury-reinvestments-purchases-faq-210211)、[机构抵押贷款支持证券](https://www.newyorkfed.org/markets/ambs-treasury-faq-01292021)和[证券借贷](https://www.newyorkfed.org/markets/sec_faq)。它们是公开市场操作，不能直接解释为加息或降息。

```bash
bash run.sh value_nydesk.py
bash run.sh value_deskresults.py lock
bash run.sh value_deskresults.py diagnose
```

- 2019 年 1 月 1 日至 2022 年 1 月 6 日，分季度获取 52 个原始回复并记录来源和摘要。共 4,740 条，其中 3,730 条符合纳入规则。排除 415 条更新时间不合规的记录、43 条其他形式的抵押证券操作、552 条展期。完整文件只在本地保存。供使用的摘要为结构化字段拼接，保留操作类型、报送量、接受量，不含事后价格、交易对手或后续结算细节。
- 要求更新时间在操作当天且不早于截止时刻。无时区字段按纽约时间解释，再留一小时。只准使用严格早于预测时刻的记录，同时检验再延迟 24 小时。网站说明操作后发布汇总，仍无法保证当前存档逐字等同当年的首次发布。一小时缓冲是实验假设。
- 在同一种操作中选可见的最近一条或两条，相同发布时间不强行排序，过期 14 天后退出。比较报送与接受总量的对数、与上次的对数变化、只读时间。只在较早历史有至少 12 份不同发布时才列入训练探针。每 16 个时点只用此前已结算的标签。不同任务共享目录和规则。多个操作的提交量可能和接受量相同，不能计作两份独立信息。
- 共 60 个训练期诊断组合。日经拟合段 154 个时点，153 份不同的证券借贷摘要。借贷量变化相对常规背景宏 F1 +0.810 个百分点，AUROC +0.295，单独使用时钟 +0.198、−0.002。额外延迟一天后，量的变化 +0.930、+0.854。此处尚未把查询机会交给模型选择，属于资料筛查。没有独立证明自动搜索优于固定资料或 Agent 优于自动搜索。

### 同一预测时段的版本变化

研究问题为「上一次预测以来，外部消息有没有新增事实，能改变当前常规预测」。预报要求同一地点、产品和有效时间区间，操作公报要求同一公布序列且为新到消息，不能用下一次发布时间替代本次发布时间。前后两个版本算两条读取成本。对于操作量，归档值是金额，文字索引只描述当期方向。所有任务复用一套实现，按实有资料形成候选。无对应记录时保留原预测。负对照不参与训练。

```bash
# 前置步骤为已有的版本对齐、盲读、市场操作公报归档。每个阶段先核实旧结果。
bash run.sh value_releasedpairs.py early plan
bash run.sh value_releasedpairs.py fit plan
# 先核对物理 0 空闲且为 3090，另一个允许的映射为物理 1、逻辑 3
CUDA_VISIBLE_DEVICES=2 bash run.sh value_releasedpairs.py early embed --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_releasedpairs.py fit embed --physical=0
# 需等对应阶段的盲读结果完整
bash run.sh value_pairpulse.py early reference
bash run.sh value_pairpulse.py fit reference
bash run.sh value_pairpulse.py early delayed
bash run.sh value_pairpulse.py fit delayed
```

训练前段先预热 40%，以后每 16 个时点用当时已结算的历史重估。相同截止时间不拆批，同一序列在一天内无论多少条记录，权重合计一。基础概率、覆盖时段、已发时长、两版间隔作为条件变量。分别估计新版、旧版、纯时间、版本差、联合读法及区间标签读法。用两种增量在类别空间的投影限制修正，方向冲突则精确回退。训练时可见的分时标签只校验已结算的日期，不进入搜索。收益表 `impact/{reference,delayed}/{early,fit}/complete.csv` 为逐来源训练诊断。日期加权的损失改善、改对减改错均为累计量，不能当作最终七项宏 F1。延迟版本把所有市场操作额外推迟 24 小时。

### 由前后版本的真实得失来训练下一次搜索

在有候选的每个历史时点，把真实的新旧资料作为一对。先固定基础预测和判读规则，再计算每一对资料相对不改预测的概率损失改善。挑选例子时同时要求绝对改善和优于同日均值。某一天两条资料都使预测变差，就不能把其中一条当作成功示范。截止日前尚未结算的目标全部剔除。

第一轮有 36 个「判读规则、待纠正类别」组合，每个组合给 3 个例子，跨来源自由出题。展示相同例子，有真实、隐去得分、反转偏好三种反馈。隐藏组仍见到筛选过的例子，无法代表从未学习。90 个不同提示返回 87 次搜索和 3 次停止，按分配还原为 108 个位置，103 个搜索、5 个停止。真实反馈产生 33 项搜索、3 项停止，相对隐藏反馈改变 11 个位置，相对反向反馈也改变 11 个位置。三组共 20 个不同的有效查询。提示去重数、决策数和实际检索数分开统计。

拟合后段前 2/5 已结算日期用来执行第一轮问题，候选含所有初始提案、四种自动检索和不搜。按同预算逐日回报给每个问题定价。不搜价值为零。至少 12 天实际修正、累计概率误差下降、净改对非负，才有正价。第一轮的不同提示可产生多种说法，所有说法都只能按实际历史回报竞争保留。把各提案的得失、相对当前胜者的遗漏示例交还给 9B，重新生成新问题，同时测量隐去或反转本次反馈。单独改写每个问题，格式失败或越权停止回到原题。9B 权重固定，学习发生在候选、决策回报和修正幅度上。

后 3/5 的日期只给已经提出的问题、自动检索与不搜定价。选题只看到基础概率和更早回报，搜索结果到达以后才能采用或拒绝。同类资料使用同一个判读器，自动策略含最新、预测原问题、直接学习同日相对收益的向量、再加类别条件学习的向量。全量读取另计成本。所有手段能查相同的材料。缓存预计算每个反事实的判读值，线上等效预算单列，每命中一对读取两个版本。复用旧版预测分数时，从冻结候选表按行号复原发布时间，旧分数列与旧时钟分开核验。

主比较是强自动背景后的联合策略，分别对固定背景、原强自动、自由挑日的自动策略、完全相同日期和判读器的自动策略。用同日换证据判定选题价值。另看仅时间信息、新版、旧版、禁止保留、取消不搜、所有操作多延迟一天。时间组保留命中、来源、覆盖时段、两版发布时间和基础概率，仅判读阶段去掉内容。四格比较对齐第一轮和第二轮、原始题目和关键词。所有分配行计分。共同可执行组在任一方法不能搜索时让各组一起回退，另报实际分配。禁止用此组冒充所有日期均成功检索。

```bash
bash run.sh value_pairlessons.py plan
for step in write approve embed
do
  case "$step" in
    write|embed)
      bash ../event_replay7/ready_gpu.sh 0 2
      CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairlessons.py "$step" --physical=0 ;;
    *) bash run.sh value_pairlessons.py "$step" ;;
  esac
done
for step in train revise merge words accept embed
do
  case "$step" in
    revise|words|embed)
      bash ../event_replay7/ready_gpu.sh 0 2
      CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairupdate.py "$step" --physical=0 ;;
    *) bash run.sh value_pairupdate.py "$step" ;;
  esac
done
bash run.sh value_pairpolicy.py
bash run.sh value_pairorders.py cal
bash run.sh value_changebank.py cal
bash run.sh value_spanreader.py cal plan
bash run.sh value_releasedpairs.py cal plan
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_spanparallel.py cal read --physical=0
bash run.sh value_spanparallel.py cal seal
for program in value_spanreader.py value_releasedpairs.py
do
  bash ../event_replay7/ready_gpu.sh 1 3
  CUDA_VISIBLE_DEVICES=3 bash run.sh "$program" cal embed --physical=1
done
bash run.sh value_pairpulse.py cal reference
bash run.sh value_pairpulse.py cal delayed
bash run.sh value_pairreader.py cal
bash run.sh value_pairfactor.py components
bash run.sh value_pairfactor.py inference
```

### 预报适用时间的变化与重复判读检查

前段纽约 350 个历史时间点里，251 个时间点要隔一天才进入标注目标期。后段 234 个时间点全部从截止时刻开始进入目标期。旧金山和休斯敦的前段分别有 247、259 个隔天目标。只按当时可知的提前量分组，不移动截止时间、目标时间或标签。

对照已结算的分时标签，在每天总权重相等时，纽约分区公告新版对当即进入目标时段的区间 AUROC 为 0.862，隔天为 0.635。只用新旧版本之差分别为 0.657、0.465。当前基础概率在这两个子集为 0.802、0.787。休斯敦新版为 0.817、0.679，旧金山 0.594、0.493。均为样本外推前的分段描述，季节等也有差异，不能单独归因于提前量。区间识别与最终整日预测分开。只看已结算的拟合数据，再比较所有历史与相同提前量历史，返回资料固定到同一行。只有一个提前量时复用已冻结的预测。

```bash
bash run.sh value_revisionclock.py early
bash run.sh value_revisionclock.py fit
bash run.sh value_horizontest.py fit
bash run.sh value_horizontest.py diagnose
```

校准段大量独立的新提示可用下列方式取代上面的单进程判读，二选一。先完成计划。每个不同提示用散列排序后交给一个进程，去掉先前所有阶段已有的提示，两个分片无交集，全部对照共享合并结果。每卡启动前检查物理型号和占用，进程内部再校验可见设备与 UUID。仅在对应卡可用时运行，分片可以先后执行。发生中断只补缺失键。合并时检查交集、全集、概率长度及和、摘要。累计用时为各分片用时之和。

```bash
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_readhalves.py cal read --part=0 --physical=0
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_readhalves.py cal read --part=1 --physical=1
bash run.sh value_readhalves.py cal seal
```

### 两轮检索的决策记录与合约匹配

- 第一轮历史回放在 36 组题目里有 13 组不搜、19 组自动严格领先、2 组自动与自主并列、2 组自主严格领先。纽约这一组真实、隐藏、反转提示的回报相同。另一组来自旧金山，隐藏提示给出的题目领先。相同收益先选不搜，再按预定顺序取第一个。隐藏或反转生成的提案只能以实际历史收益参与第一轮候选保留，第一轮整个提案池不能算作纯真实反馈。
- 第二轮真实反馈改变 18 个位置，3 个天气、15 个金融。相对第二轮隐去反馈，15 个位置不同。相对反转反馈，11 个位置不同。改写阶段 34 个不同输入，224 项可执行、28 项因原题停止而跳过，无解析失败。初次启动在调用模型前因改写目标文件名不一致退出，修复仅接受精确匹配的两个脚本版本与原始指令，后续记录修复代码摘要。未重复旧判读和提案。
- 训练校准预测查档前，强自动背景下联合方案预约 341 个时点，自动策略也预约 341 个。联合方案的 15 次语言提案是旧金山 14 次和日经 1 次。候选中虽有新题，实际没有直接采用第二轮新题。必须报告这一点，并通过独立的四格试验给所有新题同等机会。
- 按提前量分别训练后，用原题检索和新版读数，拟合后段纽约相对常规宏 F1 从 −0.57 变为 −0.12 个百分点，旧金山从 −0.16 变为 −2.48，休斯敦从 −0.85 变为 −0.06。将这一诊断作为负结果保留，不改已有策略。

第二轮提出日经 225 期货结算价。股票指数、汇率、相关基金与其他证券的交易信息都不能充当该合约的结算价。后续另行扩充时，使用[新交所日经 225 期货说明](https://www.sgx.com/zh-hans/derivatives/products/nikkei225futuresoptions)中的 NK，按[历史结算价说明](https://www.sgx.com/zh-hans/research-education/derivatives)在下一工作日新加坡时间 14 时以后可用。日历来自[新加坡人力部](https://data.gov.sg/datasets/d_8ef23381f9417e4d4254ee8b4dcdb176/view)和[东盟 2019 年假日表](https://asean.org/wp-content/uploads/2018/12/4.-ASEAN-National-Holidays-2019.pdf#page=4)。[公开文件示例](https://links.sgx.com/1.0.0/derivatives-daily/5888/FUTURE.zip)的寻址参考[开源数据接口](https://github.com/akfamily/akshare/blob/main/akshare/futures/futures_settlement_price_sgx.py)，每次从文件内核对交易日。原始日表仅本地个人非商业研究使用，不上传或再分发。

可见时间取上述发行时钟与档案时间按 UTC 解读两者的较晚者，再留 1 小时。现时发布说明与档案时钟不能完全证明当年的逐条上线时刻，另看延迟一天。只使用上个预测截止以后新到达的文件。报价须有效且有实际成交。当日成交量唯一最大的合约，必须能在已公布的上个连续文件中找到相同合约。跨月、缺件、两个发布时间重合、超过七天、当日多个并列主力一律不作版本比较。每个任务使用同样的时间筛选。此次扩充不进入已锁定的校准比较。

```bash
bash run.sh value_sgxsource.py
bash run.sh value_sgxsource.py --offline
bash run.sh value_sgxsession.py lock
bash run.sh value_sgxsession.py diagnose
```

### 检查整份公告能否回答所提问题

先将同一时点、同一发布者、相同版本对的所有对齐区间还原为一份材料。覆盖率按区间并集统计，缺失的时段不补成无事件。分段文字使用已有的 9B 判断，同时按每类最强支持与时长加权均值概括整份公告。切开一段重复文字不会改变读数。操作总量和指定期货结算价沿用原数值，禁止把汇率与现货解释为期货结算。两种类型都用同一套回归预测基础模型的剩余误差。一个预测日一个投票权，无论有多少站点和段落。保留时间、整体读数和版本变化三个对照。

仅根据提出新题之前已出现的发布系列和任务时钟建立目录。用 9B 评估查询指定的实体、实际字段和资料类型是否匹配。对每个查询与目录项目轮换三次选项位置，区分直接可答、相关或只能部分回答、完全不能回答。核验前看不到当前返回的数值、预测结果或未来档案。独立报告严格一致与多数同意。此项检查是可答性，不能把匹配率直接写成预测收益。日表档案只有表头时记录为空，不猜交易日，不用下一份价格补空。

```bash
for lag in reference delayed
do
  bash run.sh value_wholeissue.py early "$lag"
  bash run.sh value_wholeissue.py fit "$lag"
done
bash run.sh value_issuename.py plan
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_issuename.py check --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_issuename.py embed --physical=0
```

### 实际采用与强制替换的区别

旧的区间方案在原训练期的 1,067 个校准样本上得到下列结果。每个数字都包含未发起搜索、返回空、阅读后维持原判断的预测。按任务等权，取三次基础训练的平均宏 F1。这里以及后面出现的校准结果均反复用于开发，时间块区间只描述样本变化，不能消除多轮开发偏差。

|条件|宏 F1（%）|新增请求|语言提案|命中|改概率|任一种子改判|
|---|---:|---:|---:|---:|---:|---:|
|固定常规背景|75.812|0|0|0|0|0|
|强自动背景|77.242|0|0|0|0|0|
|强自动背景再自动选题|77.112|341|0|336|215|16|
|同日同读者自动选题|77.175|341|0|336|217|16|
|联合|77.187|341|15|336|218|18|
|单用语言提案|77.052|311|311|306|160|8|
|上述日程换成自动|77.110|311|0|306|173|10|

- 联合方案与同日自动比较，只换到 8 份不同资料，6 天概率有差异，2 天有种子的类别发生差异，多数投票的改对和改错均为 0。宏 F1 差 0.012 个百分点，配对区间 [−0.097, 0.123]，本轮比较校正后 [−0.183, 0.206]。和不做追加查询的强背景比为 −0.055。正文与只保留元数据相比为 +0.435，校正区间 [−0.420, 1.235]。
- 联合日程没有采用二轮新题。固定自动日程，四格实际分配按两种词法平均，二轮改题相对一轮为 −0.116 个百分点，改写关键词为 −0.018 个百分点，校正区间分别为 [−0.491, 0.444] 和 [−0.234, 0.171]。另外在都能执行的条件下各为 −0.037、+0.029。不能将共同可执行的结果外推到全部检索。
- 新增资料中，740 份日表 738 份包含记录。日经拟合段 154 天有 149 天得到同一合约的两版结算。用本次价和变化值分别相对未改预测降低 0.35 和 1.56 个百分点。目录核对共 312 项，102 项得到 9B 多数同意，60 项一致同意。这些比率衡量对应关系。新增档案的收益单独测量。
- 用新的整份材料训练，先从更早的历史学习同一来源与方向下的修正幅度，再在拟合段后 3/5 按实际反馈给每一项检索定价。自动策略可直接学习任一公告系列，无需生成一句话。语言策略可使用题目和改写后的查询，按多数同意筛选候选。归零的错误信息和没有记录都保留在样本里。最初定价读取了未保存的结束时间字段，在生成任何任务文件前停止，改为由冻结的行号回查原预测目标的结束时间。

```bash
bash run.sh value_issuecredit.py
```

### 选整份公告后，谁贡献了增量

定价和预约在查询任何校准期档案之前完成。优先自动对照解决同价，发行方直达也纳入。对同一判读规则和时点，可用自动竞价选出的发布者替换语言提案。各组每次请求最多取一对完整公告，全计分。单次请求的段数可能不同，另记实际段数。适用性判断造成的空返回保留，停止不计请求。首轮题、二轮题各有原句和改写词。保持自动的预约及读法，若是直达则用相同读法下最高自动报价确定比较哪个提问位置。四组共同可执行只要求事前有查询，不能按事后命中筛样本。另报全部分配。

|原强自动预测后的动作|请求|命中|覆盖段数|命中保留|改概率|任一种子改判|宏 F1（%）|
|---|---:|---:|---:|---:|---:|---:|---:|
|不追加|0|0|0|0|0|0|77.242|
|联合竞价|192|188|384|89|99|5|77.159|
|独立自动|192|188|384|89|99|5|77.159|
|只允许语言提案|70|69|179|35|34|2|77.185|
|上述同日同读法自动|70|69|162|41|28|3|77.246|
|取消事前不搜|367|277|556|150|127|10|76.920|
|不应用检索后的缩放|192|188|384|27|161|20|76.931|
|读数只用时钟和结构|192|188|384|54|134|11|77.109|

在 1,067 个训练期校准样本上，联合策略 192 次全部为自动方法，含 77 次直达。完全等于独立自动。只允许语言方案时有 49 次换了资料，38 次改变概率，1 次改错。与同日自动相比 −0.061 个百分点，本轮校正区间 [−0.306, 0]。改题和改词在实际分配及共同可执行两组都是 0。二轮问题查了 192 次，首轮只查 116 次。查到不同的资料和多查资料本身都不能判定有收益。候选中的新版合约和可答性检查没有改变这 70 次查询的实际资料。保留原预测的必要性也没有得到独立确认。

```bash
bash run.sh value_issueorders.py cal
for lag in reference delayed
do
  bash run.sh value_wholeissue.py cal "$lag"
done
bash run.sh value_issuereader.py cal
bash run.sh value_issuefactor.py inference
bash run.sh value_issuefactor.py components
```

### 只看降水与波动可能漏掉什么

前面的单篇检索曾把「有降水」当成「符合原题的雨」，以及把「波动率有变化」当成指数跨过了指定界线。为分开这两件事，复用原始发行与成交记录，恢复本次截止之前能核实的量级、期限、地理位置和方向。资料由人工编写的公开数据适配器扩充。所有检索者都能看到新的索引。制作这批资料不能归为 9B 自主发现，也不使用任何结果标签。

1. 从原有的 [IEM 预报归档](https://mesonet.agron.iastate.edu/nws/text.php) 读取三处气象局发布的完整站点预报。过去只解析每份公报中一处站点，这次展开 30 处。核对归档、报头、办公室和站点时间，取最晚值加 30 分钟。另查再延后一小时。严格早于时点且不超过一天。同一站点的同一发布时间若有冲突则不返回。按[美国气象局的预报格式说明](https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf)保留 12 小时降水量上下界和整段降水概率。区间按印刷时间结束。3 小时降水类型是时点快照，缺某种代码只表示未提及。累计量只保留完整数值和真实重合时长，禁止按比例截取再当成当地观测。
2. 从[已有的 SPY 成交档案](https://huggingface.co/datasets/syncster-data/historical-market-data/tree/eff0dac55d843b3b83caec819efa213021a3e3e5)恢复价差。每分钟、同一合约到期日、同一方向，按同期基金末价上下 0.5%、1%、2% 找到包住待查位置的两档相邻行权价。两侧的绝对距离均不超过现价的 0.5%，档间距至少为 0.1%。权利金差除以行权价差，按方向统一符号，超出 [0,1] 的打印记录单独计数并排除，不截断。可用 3,016,073 组，剔除 1,556 组。上下两个方向再按相同分钟和到期日配对，使用离截止至少 20 分钟的 30 分钟窗口。只有两次以上配对且窗口末 5 分钟有记录才用。采用最近有资料的一种到期日，另测数据多延迟 60 分钟。基金与指数、盘中与收盘、同分钟与同一时刻、成交价差与跨界概率均需区分。
3. 原始档案只在本地。99 份气象压缩包中，5 次发行因报头时间不合被排除，其余 241,676 个站点块中保留 241,638 个，36 个时钟不确定、2 个分段异常。在两种时延口径共形成 64,137 条站点候选和 3,612 条期权候选。一个材料可以出现在不同查询中，这些数不是独立样本量。两类适配器均未使用已发生的结算结果。

```bash
bash run.sh value_verticals.py
bash run.sh value_pointshelf.py
bash run.sh value_boundarycards.py
```

### 把问题从查找出版物缩小到一次要核实的事实

原来按整条记录读，平均所有站点时，纽约在拟合后段 234 个时点相对常规宏 F1 低 0.46 个百分点，拉瓜迪亚机场单站高 1.17 个点。按同样读法，旧金山全站平均高 0.21 个点、休斯敦低 1.23 个点。单站例子来自事后排查，不能据此挑站。检查每个位置与实际字段能否对同一预测产生独立作用。金融成交时钟下，期权两个方向的差只表示同期相对价差，不能代替日经行情。

- 拟合前段先留 2/5 建立查询索引，并启动预测。其余时点每 16 个更新一次，不拆同一截止时间。每批读取严格早于批首结算的记录。用历史经验分布转换字段，去掉已有概率、时段、时效和记录范围能解释的部分，用剩余量拟合分类概率的误差。对每个量都与同刻原预测比较，一天多条记录时当日权重合计一。该读法看不到是谁发的查询。另保留整份读、单个机构读、仅元数据三种读数。参数和读数明细分别在 `threshold_records/read` 下保存。
- 索引以更早可见的种类和站点建立，30 个气象站点各有 20 种时段聚合字段，三档行权价位置各有 12 种，去除完全重复的窗口统计。实际可见的集合再受决策时间和地区约束。只开放原时点能看到的资料。预测前没有查看本轮命中、读数或结果。其他时钟没有匹配材料的任务仍全部保留。
- 9B 每个时点可依据当日摘要、常规信息名称、原预测与最接近的类别、目标时间和更早反馈，写自由搜索主题或停止。提供历史素材与得失，不把候选写死在生成动作中。拟合段 406 个、校准段 367 个可改判时点。两段首次提问均只看早段已结算的反馈。拟合段从常规预测出发，校准段从强自动背景出发，两段不能直接比较。主题可以包含诸如 1% 的检索条件，禁止把将来的读数写成证据。另写搜索词的步骤只接受改写或保留，格式错误退回原题，不能把停止换成检索。原文逐条缓存，完全相同的输入不重新生成。
- 拟合段和校准段的 773 个首轮提示互不相同。先检查重叠，再分卡并行第一轮。可顺序执行。第二个进程从主库只读复制命中的键，其他结果单独落盘。校准提问没有访问本段的预测结果标签。改写和校验仍共用主缓存。

```bash
for lag in 0 3600
do
  for phase in early fit
  do
    bash run.sh value_boundarywalk.py "$phase" "$lag"
  done
done
for step in prepare early fit
do
  bash run.sh value_boundaryterms.py "$step"
done
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_boundaryterms.py embed --physical=0
for phase in fit cal
do
  bash run.sh value_boundaryask.py "$phase" plan
done
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_boundaryask.py fit initial --physical=0
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_boundarystream.py --physical=1
for phase in fit cal
do
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_boundaryask.py "$phase" initial_words --physical=0
  bash run.sh value_boundaryask.py "$phase" approve
  bash ../event_replay7/ready_gpu.sh 0 2
  CUDA_VISIBLE_DEVICES=2 bash run.sh value_boundaryask.py "$phase" embed --physical=0
done
```

### 核对搜索对象并把实际结果交回给 9B

初始相关度在完整目录说明上混合词项和向量排名。目录标题同时提及所有返回值，导致拟合段 51 次“旧金山机场降水”指向圣何塞，39 次纽约降水概率指向纽瓦克的降水量下限，三次轮换判定也可能一致接受。保留这些误配。再以站点、统计量、变量的实际名称匹配，向量只在并列时决定先后。适配器拒绝小时级与非小时级、价格与期权价差、概率与降水量等混淆。某一种天气的子类不能代表全部降水，除非明确问到该类。仍用轮换字母的 9B 三次判定，对同一提问和字段只算一次。匹配表示符合规则与多数票，不能当成人工标注的真值。所有策略在当时可获得的相同资料上取值。

- 第一次模型提出的 406 个原题只有 39 种。核实字段后，原题能回答 171 次，另写关键词能回答 175 次。拟合段纽约原题 54 次，净改对 −1.67 次，旧金山 60 次净零，休斯敦 57 次净改对 3 次。净次数先逐个训练种子算再平均。两项金融任务都没问到可实际返回的量。这些是拟合诊断，未用校准得分修补检索。
- 固定较早的提问和匹配资料。每一笔已结算的尝试按相同日期原预测记分，未命中和不适用计零。把原问题和原关键词的结果、两期收益和改对改错数、以前在相似预测下评估的候选量，随当前预测交回 9B。用真实、遮掉得失、得失反转三组。三组均保留历史候选本身和命中次数，候选的构造用过历史表现，所以隐藏组只隔离显式反馈的价值。允许不搜、保持、改题和再次撰写搜索词。模型参数固定，这一步是推理时从已结算经历更新决策。固定自动方法同样能看齐全的早期反馈。这里测历史资料库的单项检索，未对当前互联网实时搜索质量作推断。
- `matched`、`fields` 分别保留旧匹配和第一次修正。最后一步最早的两份 `quantity` 缺少适配器代码哈希，保留原件，并在 CPU 对全部 195 和 141 个提示的键、结果与逐行记录逐一校验后写出 `verified`。新环境直接写包含代码哈希的 `verified`。已缓存的 9B 判定没有重跑。

```bash
for phase in fit cal
do
  for step in resolve fields units
  do
    bash ../event_replay7/ready_gpu.sh 0 2
    CUDA_VISIBLE_DEVICES=2 bash run.sh "value_boundary${step}.py" "$phase" --physical=0
  done
done
bash run.sh value_boundaryfeedback.py cal plan
for device in 0 1
do
  bash ../event_replay7/ready_gpu.sh "$device" "$((device+2))"
  CUDA_VISIBLE_DEVICES="$((device+2))" bash run.sh value_boundaryfeedback.py cal "$device" --physical="$device"
done
for step in keyword seal embed resolve
do
  if [ "$step" = seal ]
  then
    bash run.sh value_boundaryfeedback.py cal seal
  else
    bash ../event_replay7/ready_gpu.sh 0 2
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_boundaryfeedback.py cal "$step" --physical=0
  fi
done
```

### 逐日核实单个量的预定比较

主策略为 `strict_policy_true_words`。从已有强自动背景出发，9B 在获得反馈后选择主题并改写。拒绝无对应字段者。在历史总体及按先验相似度加权的记录上，增益为正、净纠错不为负且响应数足够才付费，同一规则给自动策略。读数变化分支持、反对原先概率最大的类别两种情况。每个量分方向用更早已结算记录估计一个区间 [0,1] 内的最小二乘系数，该方向响应少于 12 次则保留原预测。统计控制同享全部历史量及相同读法。无匹配、提问失败和未使用证据都保留原预测，逐个样本逐个种子检查。

比较包含常规预测、自动背景、已有额外查询策略、新自动检索、按主策略的日期同预算自动检索，以及天气/期权返回延后 60 分钟、去掉实测字段、去掉保留机制、恢复被主动放弃的搜索等对照。元数据组保留命中状态、年龄、记录覆盖和计数、相对坐标或档位距离与到期天数，字段值完全移除。两阶段语言对照分为实际付费与共同生成有效问题的日期，后者在返回前确定，拒答继续保留，额外记录分配名额与实际可执行数。四格中的主题与措辞效应分别按另一个因素两个水平平均，保留交互项。反向与遮掉反馈组用于区分措辞和学习。

下单前不产生校准段读数，冻结所有策略预测后才计算校准指标。主对比包含 27 个差值，语言分解另作一组，均给出组内多重比较校正。过去使用过同一校准段，多轮筛选的影响仍在。以下命令仅针对训练期校准，不读取原测试答案。

```bash
bash run.sh value_boundaryorders.py cal
bash run.sh value_boundarywalk.py cal 0
bash run.sh value_boundarywalk.py cal 3600
bash run.sh value_boundaryreader.py cal
bash run.sh value_boundaryfactor.py components
bash run.sh value_boundaryfactor.py inference
```

### 有停搜但没有实际查询的失败对照

校准段 1,067 个样本中有 367 个在修正幅度内可能改变类别。其余 700 个继续计入。真实反馈下，主动停搜 258 个，格式错误 0 个，未找到合适字段 32 个，另 77 个满足语义匹配却不满足先前确定的历史收益条件。命中次数为零。遮掉得失主动停搜 189 个，反转得失停搜 218 个。这两组同样没有买到任何量。真实与隐藏组有 75 个时点在搜与不搜上不同。不能把这个差别当成准确率收益。

|校准策略|新增请求|改概率|宏 F1（%）|AUROC（%）|
|---|---:|---:|---:|---:|
|固定常规|0|0|75.812|85.493|
|强自动背景|0|0|77.242|86.229|
|再自动查一个量|367|306|77.513|86.315|
|只在 9B 主动停搜时用自动补查|258|205|77.320|86.309|
|9B 通过全部检查|0|0|77.242|86.229|
|9B 去掉历史收益检查|77|77|77.107|86.212|
|9B 连不匹配的首项也读|109|99|77.129|86.203|

- 主策略相对强自动背景为 0。相对新增自动检索为 −0.270 个百分点，组内校正时间块区间 [−1.077, 0.310]，多数投票 1 次改对、6 次改错，精确 McNemar p=0.125。相对补回停搜查询为 −0.078，0 次改对、3 次改错，p=0.25。只有 109 个时点四个语言组合都能写出有效问题，按这组事先分配的名额比较，选题 +0.0047 [−0.080, 0.093]，改词 0。实际付费时两项均为 0。
- 旧金山机场的概率、休斯敦机场的降雨描述和降水概率分别解释了 21、46、10 笔被历史规则拦下的请求。这三项在更早的总体样本里净改对为 −1.33、−0.67、−2.33。另有 16 次完整合约名虽与索引逐字相同仍被 9B 判作间接对应，改写又丢失了档位。后者是匹配规则的问题。区间和负结果原样保留。

### 对同一拒绝理由再提问

修正仅限忽略大小写与空格后逐字相同的完整名称，改写遗失精确引用时保留原问题。没有删减数值、正负号、位置或时段。把这个修正单独应用到原缓存，可恢复 16 次请求。另把早次反馈中的原提案、是否可用和具体拒绝原因以及按历史价格筛出的可查询例子交给同一模型。最多展示 6 个，按字母排序，允许提出示例以外的查询，始终允许不搜。三组共同看到真实反馈版本的前一步提案。这次反转或遮掉的仅为追加示例的得失。合约或资料是在正式提出查询后才打开的。

自动对照可访问与模型完全相同的 600 个气象字段和 36 个期权字段，实际按地区和可用时钟决定能否购买。单一可用量时只能决定是否购买。分开记主动停止、其他拒绝、唯一可选、与自动相同、多选且换题。评分含全部日期。另保留依次施加主动停搜、其余拒绝和改题三步的自动对照，三项差之和等于主策略对自动的净差值。机制对比共 33 项，新旧两轮均使用相同的观测缓存。第一次启动前检查发现临时切换输出目录会影响上一轮校验，故入口在切换命名空间前核实原路径。没有重复生成完成的提问。

```bash
bash run.sh value_boundaryretry.py cal plan
for card in 0 1
do
  bash ../event_replay7/ready_gpu.sh "$card" "$((card+2))"
  CUDA_VISIBLE_DEVICES="$((card+2))" bash run.sh value_boundaryretry.py cal "$card" --physical="$card"
done
for step in keyword seal embed resolve
do
  if [ "$step" = seal ]
  then
    bash run.sh value_boundaryretry.py cal seal
  else
    bash ../event_replay7/ready_gpu.sh 0 2
    CUDA_VISIBLE_DEVICES=2 bash run.sh value_boundaryretry.py cal "$step" --physical=0
  fi
done
for stage in orders read components inference
do
  bash run.sh value_boundaryround.py cal "$stage"
done
```

### 改问、条件完整性与搜索增益

- 改问真实反馈有 4 次格式错误，0 次主动停搜，174 次未匹配，188 次查无历史净收益，真正发出 1 笔请求，没有分类改善。全量校准的四格分解中，选题 −0.0073 个百分点，关键词 +0.0073 个百分点，组内校正区间都跨零。在四种问题都成功生成的日期分别为 −0.0252 与 +0.0073。
- 有 50 次档位和统计量都写对了，只是省略介词，判定为代理变量。改写又丢失了档位。另有一笔把机场代码 SFO 匹配到圣何塞。为此保留旧结果，仅用缓存检查额外规则。对完整名称忽略冠词和少量介词，保留符号、小数点、方向、量名和聚合方式。凡机场名称无法确认，不允许用另一个机场代替。完整主题有明确条件、改写遗失时退回主题。逐样本冻结后，用 `bash run.sh value_contractcheck.py cal` 做配对分析。
- 共 58 次调用，57 次标普和 1 次日经，均有返回。两次保留原预测。53 个返回字段与同日自动完全一致，5 个换量。七项等权宏 F1 为 77.253% ± 0.796%，同日自动 77.267% ± 0.807%，全量自动 77.513% ± 0.568%。相对同日自动 −0.013 个百分点，14 个差值校正后区间 [−0.116, 0.081]，多数投票 0 次改对、0 次改错。和强自动背景相比 +0.011 [−0.119, 0.231]。相对元数据 +0.472 [0.088, 1.201]，主要是去掉读数会损害原预测。不能归为自主提问的价值。遮掉反馈 77.307%，高于真实反馈。额外延迟一小时后真实组 77.236%，不支持稳定获益。

### 从每个时点的实际自动预测计算后续回报

之前训练过程中相对固定常规背景记分，部署从四步自动背景开始。这个差异会使已用信息被再次计入。现在将自动方法恢复到拟合段，在每批开始前只用此前成熟的结果，按 16 个时点推进，不拆相同预测时刻。离线重新核算提案回报与收费，复用每个时点之前已有的内容读数、意见与语义向量。原始读者按原训练阶段的参数工作。首条材料、同批独立确认、已知日历和例外查询均可放弃。缺少合格历史时严格保持。死亡率只有原始预测。

```bash
bash run.sh value_anchorpath.py
```

- 使用既有 1,067 个校准预测做无标签对账。四个节点逐样本、逐种子的最大概率差均为 0，类别和查询日程没有差别，调用分别 147、57、44、196 次。第二次查证的费用来自独立查询流水，前一轮输出中的 request 记录只保留首次查询。
- 在 1,105 个拟合时点，四步产生 245 次请求，涉及 219 个时点。131 个时点平均概率有变化，27 个时点至少一个训练种子改变分类。纽约有 11 次问题指向了波动率指数，说明仅凭往期得分与语义相似度可能选错证据，不能把偶然相关解释为真实机制。校准期纽约的首问均为区域降水预报。各时间段分开记账。原训练期尾段和原论文测试仍未用于调参。

### 在已经查过资料的基础上学习下一问

固定自动检索实际走过的路径。重新计算每个时点从当时概率出发、单独增加一项已发布读数的改变量和收益。较早部分用当时可用的常规背景，拟合后段用已对账的自动背景。共有 949 与 1,062 个能逐一还原的记录，涉及六项，死亡率只保留为负对照。通过日期和成熟时刻检查，早段信息不能越过拟合段首日，拟合反馈不能越过下一段首日。先测试按早段经验直接追加第一名，按任务合计净多错 10.33 次。各处纠错数均先在同一训练种子下相减再对三种子求均值，可能为小数。

在原档案中将 2,948 项带任务的测量字段编入查询目录。先用较早历史筛选有至少 12 次响应、半布里尔分数降低且净纠错非负的测量。到第二次问时才要求两期分别满足条件。仅 116 项能通过。把拟合段的收益基准恢复到常规背景时，有 206 项在该段改变入选状态。不能因为在两个时期中有一项能通过就认为查询有用。

9B 看到时间序列摘要、目标、既有预测、已请求的资料、少数可查事例和上次可获得的历史反馈。可以停止，也可以自己提问并另外改写。问题与查询返回分开存储，首轮在两个时间段使用同样的早段经验。用语义与词项两列排序的倒数之和查档案，名次常数 60，已知代码及明确命名的合约档位用于约束。剩余不一致仍有可能。例如查询日经可能只命中其他相关基金，询问讲话可能只查到期权。只把读数作为它自己所对应的量，记录无约束第一名、实际返回量和在原表的名次。实际返回并不保证完整回答了问题。

- 早段的经验用于 395 个拟合时点。初问产生 97 种不同主题，含改写共 137 条不同查询。395 次初问均未停搜。两种方式各有 394 次获准、380 次可读取。主题净多错 6 次，改写后净多错 5.67 次，直接用任务句净多错 6.67 次，按先验收益自动选题净多错 10.33 次。候选读数按原始有界步长测量，未在此处调出最终缩放。结果只用于定位和指导后续提问。
- 在下一段，用同样的 367 个时点和初问做真实反馈、隐去和反向三个处理。反馈包含上次在拟合段整个策略的可用数、得分变化、净纠错，以及基于当时预测概率的相似性加权版本。额外显示目前提案经目录检索后实际指向的量，尚不查看当天的值。三组共用可查询目录、材料示例和选择价格，数值隐藏不能消除筛选所携带的历史收益信息。由此检验明示收益的增量。9B 做上下文学习，模型权重冻结。
- 使用本地 Qwen3-Embedding-0.6B，按输入哈希复用已完成条目。同一问题只调一次 9B，温度为零，三个种子对应基础预测器的训练。单元测试检查指标方向、跨时段筛选、拒答、名称、合约和两张 3090 的请求去重。以下命令在本目录运行，物理 0/1 分别对应逻辑 2/3。若卡被占用则等待。

```bash
bash run.sh value_incrementbook.py training
for part in fit cal; do bash run.sh value_incrementask.py "$part" plan; done
gpu() {
  local slot="$1"
  shift
  case "$slot" in 0|1) ;; *) return 2 ;; esac
  bash ../event_replay7/ready_gpu.sh "$slot" "$((2+slot))" || return
  CUDA_VISIBLE_DEVICES="$((2+slot))" bash run.sh "$@" --physical="$slot"
}
gpu 0 value_incrementask.py fit draft
gpu 1 value_incrementask.py cal draft
gpu 1 value_incrementsearch.py embed
for part in fit cal; do
  gpu 0 value_incrementask.py "$part" keyword
  bash run.sh value_incrementask.py "$part" seal
  gpu 0 value_incrementask.py "$part" embed
done
bash run.sh value_incrementsearch.py feedback
bash run.sh value_incrementevolve.py cal plan
gpu 0 value_incrementevolve.py cal 0
gpu 1 value_incrementevolve.py cal 1
gpu 0 value_incrementevolve.py cal keyword
bash run.sh value_incrementevolve.py cal seal
gpu 0 value_incrementevolve.py cal embed
```

### 增量提问预登记

在看本轮返回量之前，主比较固定为两阶段学习后再改写 `true_words`。沿用 7 个任务全部 1,067 个校准样本，只对预先能改变分类且有两段历史支持的量的时点提问。保留日常信息和强自动背景。与自动背景、既有双重查证、同日自动按价格、同日以任务句查档、不限制日期的两种自动、第一个提案、遮掉反馈、反转反馈、停搜改为自动补位、解除历史收益要求、用日常背景重新计价等比较。无须购买的日期保留原预测。共同下单样本由四格提案同时合格来确定，仍在全样本上评估。

- 实际采用读数时，以当时概率最高类别为参照分方向，用两段已结算的历史计算每个观测量每个方向一个 0 到 1 的最小二乘系数，少于 12 次可用响应时保持原预测。设历史候选变动为 d，系数分子为 d 与真实类别指示减先验概率的内积之和，分母为 d 平方和，均在三个训练种子上平均。系数在下单文件内锁定，算概率时严查所有无读数、零修正的样本与原预测逐位相同。
- 遮蔽保留请求、日期、选中项、命中状态，去掉读数并关闭对应的概率增量。它按构造等于强自动背景，不能把它当作第二次独立验证。延迟取严格更早的上一个截止时刻，同一截止时间的不同样本不能互相替代。强制采用设方向系数为 1。若没有发生主动停搜，停搜补位与主组完全相同，在这种情况下不可能识别放弃的贡献。
- 配对检验主组 26 项。按时段一起重采样，按任务和种子取均值，使用块长 8 并列 4 和 16 敏感性，给出校正区间与精确 McNemar。四格分解独立成组，按另一因素两个水平平均选题和关键词效应，单列总差和交互。只在训练期筛查，不能消除历轮选择的影响。

```bash
bash run.sh value_incrementorder.py cal
bash run.sh value_incrementbook.py cal
bash run.sh value_incrementcontrol.py cal
bash run.sh value_incrementcontrol.py components
bash run.sh value_incrementcontrol.py inference
```

### 反馈是否改善了一次读数的选择

结果在 `trials/incrementcontrol/cal`，查询前清单和查询后审计分别在 `settled_acquisition/orders/cal` 与 `settled_acquisition/audit/cal`。校准段的 367 个可询问时点，真实、反向、隐去反馈均没有主动停止。真实相对隐去、反向分别改变 162 和 103 条提问。真实组与初次组都能查 367 次，故共同可下单和全部时点两种分解完全重合。

| 方法 | 额外请求 | 七项宏 F1 % | AUROC % |
|---|---:|---:|---:|
| 常规信息 | 0 | 75.8116 | 85.4930 |
| 强自动背景 | 0 | 77.2424 | 86.2285 |
| 强自动背景再按历史价格选量 | 367 | 76.9065 | 86.1945 |
| 强自动背景再用原任务句选量 | 367 | 76.8632 | 86.2345 |
| 初问 | 367 | 76.9771 | 86.1528 |
| 初问加改写 | 367 | 76.9472 | 86.1591 |
| 反馈选题 | 367 | 77.0121 | 86.2078 |
| 反馈选题加改写 | 367 | 77.0121 | 86.2085 |
| 隐去反馈后改写 | 363 | 77.0501 | 86.0969 |
| 反向反馈后改写 | 367 | 77.0860 | 86.1193 |
| 取消历史支持要求，直接取排序首项 | 367 | 77.2981 | 86.3749 |
| 强制采用 | 367 | 76.9495 | 86.2932 |
| 遮掉读数 | 367 | 77.2424 | 86.2285 |
| 旧的两步自主追加 | 259 | 78.0474 | 86.4055 |

1. 反馈加改写 77.0121% ± 0.917，相对同日按价格 +0.106 个百分点，未校正 [−0.610, 0.733]，组内校正 [−1.071, 1.070]，改对 11、改错 8，p=0.648。三个种子相对其分别约 −0.276、+0.319、+0.273。块长 4 与 16 的校正区间也均跨零。相对强自动背景 −0.230 [−1.047, 0.430]，改对 1、改错 6。相对之前的两步自主追加 −1.035 [−2.204, −0.019]，预算不同。
2. 选题贡献 +0.050 个百分点，校正区间 [−0.393, 0.369]，改写 −0.015 [−0.087, 0.000]，总变化 +0.035 [−0.402, 0.354]。反馈后再改写仅在两个时点换量，没有改变分类。单看改写后的选择，真实相比隐去 −0.038，相比反向 −0.074。不能宣称主动学习了何时不搜。
3. 主组提问和改写没有格式错误。367 次请求中 67 次无读数，300 次有返回，85 次回退，215 次修改概率。仅 14 次拿到未加训练筛选的第一名，58 次与自动按价相同。旧金山部分请求想找降水，最后拿到气温。日经部分请求想找盘中量价，最后拿到债券基金。这是对原题没有答案时混入了代理变量，不能将 300 次返回都算作回答了问题。

### 补充真实可定位的正文和可核实的发布时间

依据首轮问题中出现的区域定量降水、机场观测和液态降水的需求，独立检索原始公报。新资料对所有候选和自动对照开放。额外试查的 IEM 高空预报接口没有稳定返回所需年份记录。逐分钟地面站整月包也不能证明按分钟向当时用户提供，因此没有将它们算作实时证据。

- 用 [IEM 历史公报](https://mesonet.agron.iastate.edu/nws/text.php) 拉取完整的 `QPFPFD` 和地方气候报告。每 120 天独立封存，读取时先校验来源、日期、原 ZIP 片段、正文散列和归档记录编号。同名不同内容单独保留。抓取范围由原始训练期时钟确定，不使用标注和预测。只向已公布信息查证。早些年的站点坐标用归档目录中有建档日期的站点，坐标回溯仍有不确定性。
- [WPC 当时的编码规则](https://www.wpc.ncep.noaa.gov/qpf/about_qpf.shtml)把分隔的六位数解为北纬和西经，均以 0.1 度为单位。取 0.01、0.25、0.5、1.0 和 1.5 英寸五档的预报等值线，每个站点用四条正交射线判断最近交点朝向，彼此矛盾、恰在边界或高低档不相容时置缺。近似距离按局部等距圆柱投影计算。不用虚构直线闭合跨出地图的曲线。所报为降水当量预测，可能包含降雪，不能直接等同于原任务的降雨。该编码后来已[停止发布](https://www.weather.gov/media/notification/pdfs/scn18-07wpc_qpf_pfd.pdf)。
- 分开核对 IEM 归档产品名、WMO 报头和当地签发时钟。三者相差不超过两小时，取较晚者再等半小时。时钟为估计延迟，缺少原始到达记录。单独核对印刷有效期和每个 24 小时时段的终点，早于截止才允许查询。数字档案与已购区域图片包含相同预报成分，不能直接计作独立新信息。
- 本目录下运行 `bash run.sh value_rainwire.py`，归档完整时可加 `--offline` 校验。运行 `bash run.sh value_isohyets.py` 解析已收齐的讨论。下载中可加 `--partial`，对已完成的分包只校验。

### 同一地点、版本和日期的验证

```bash
bash run.sh value_localnotice.py
bash run.sh value_dailyclimate.py
```

- 90 个原始包共 27,549 份全文。7,254 份全国定量降水讨论中 3,582 份有合格的 00 UTC 有效窗口，含多个提前量和版次，共 5,939 个窗口。同一公报中的不同日期不当独立样本。20,295 份地方气候公报中 20,237 份通过了时钟和去重核对，20,210 份有可用字段。只使用公报自己印出的当地日和时段。局地当日至下午的累计量不等于滚动 24 小时。微量标记与 0 分开，缺失用空值。
- 精确公报识别仅相对同一时段旧预报图做无标签核对。含最终稿的 1,020 个匹配日期，在图像半径 12 格内的有效点全部落在同侧、且城市中心可判定时，0.01 英寸档 2,089/2,215，0.25 档 2,614/2,646，0.50 档 2,780/2,790。去掉同侧约束按区域多数比较时，0.01 档 2,561/2,787。档位越高越少见，这个比例不是预测准确率。两者可能有边界、签发版次和坐标量化差异。
- 在训练校准的三个当地任务各 226 个时点都获得了时间合格的公报。中心 0.01 英寸档能明确判定的分别有 191、205、205 个。禁止把模糊边界解释为没有降水。按产品实际可用时间选择，不假定所有目标都从查询当天开始。提前一天发起的查询只能读当时对目标日发布的预报。

### 精确匹配检索对象，分开看报告与其中的量

```bash
bash run.sh value_replybank.py inventory
for part in early fit; do bash run.sh value_replybank.py "$part"; done
bash run.sh value_replyloss.py screen
bash run.sh value_replyloss.py learn
bash run.sh value_replyprobe.py
```

- 同一时点的问题对应具体对象、统计量、窗口和带来源编号的读数。按可用地点、时钟在较早的资料中列出可问的量。计入全国预报、当地气候公报、连续 24 个实际地面站报告、截至美股收盘前 20 分钟的 60 分钟行情、最近已发布的新加坡日经期货结算。报告内容不足时返回缺失，禁止把同类产品或不同时钟的观测当作所问对象。跨资产引用时应保留其实际名称。该目录不覆盖所有事件。
- 复用已记录的原始预测，去掉跨边界尚未结算的 7 条。2,748 条原训练时点按先后分成 1,643、1,105 条。各任务基础预测器在同样本多数表决下的 κ / 平衡准确率分别为纽约 0.453 / 72.42%，旧金山 0.290 / 61.98%，休斯敦 0.406 / 70.32%，标普 0.309 / 48.68%，日经 0.453 / 64.76%，死亡率 0.756 / 92.89%，阳性率 0.949 / 96.81%。各自保持预测边缘分布置换一万次，p 均为 1/10001。仍按原准入约定将死亡率留作负对照。两项健康数据没有对应的新读数，保留在七项结果中。
- 逐步预测时，排除目标终点未严格早于批首的全部标签。初始拟合使用早段前 40%，此后每 16 个时点更新，不拆同一时刻。五项可查任务合计 1,914 条顺序回报。对 58 个任务与资料组合，比较一次读整份报告与读其中一个量。使用相同的先验残差化、信息矩阵正则、对数尺度增量上限和概率、分类评分。报告联合建模，单量分别建模。要在两段各有至少 12 次有效更新，半布里尔损失下降且净改对数不为负。
- 整份报告只有纽约肯尼迪机场地面观测过筛。525 个单量中有 25 个过筛，其中 17 个与纽约有关。按目录顺序，把同任务、历次类别增量拉平后余弦大于 0.90 的项视作近似重复，保留第一项，剩余 8、1、2、1、3 项。相近地点的等值线及预报量高度相关。该统计仅用于诊断，不改变入选规则。通过筛查可能只改善概率甚至从未改变分类。不能把多次比较后挑出的正值解释为有效性。

### 保持问题原义的再次搜索

对原有的初问开放新增测量目录，9B 看见的是截至当时的原问题、历史摘要、强自动背景及已执行请求、可用对象与量名。各时点各自决定是否再换一个主题，仍可自由提出目录未收录的需求。每个提案在第二步可改写为检索词或保持。模型、解码、训练种子、原时点和初次提问缓存不变。候选目录是可执行范围，不保证回答所有问题。时点由允许的预测改变量能否触及任一类别边界确定。

- 搜索前按同一规则核对量名、时间、对象和单位。对同义单位与小数做规范化。要求在同一条目内找到完整必要词，且没有额外矛盾的词。多项都能回答或仍有条件没满足时不能选择。初问与写词不一致时，拒绝自动换一个对象。该方法不能保证理解自然语言的所有语义，口语省略可能造成拒答。目录中 525 个带任务的标题均能准确返回原条目。
- 地方公报报告当日累计，不能用于回答过去 24 小时滚动值。SGX 的日持仓变化不能拿来解释盘中一小时的变化。美股基金和票据不代表股票现货指数，也没有用指数日收盘价代替期货结算价。NCEI 的[在线产品目录](https://www.ncei.noaa.gov/products/weather-climate-models/national-digital-forecast-database)在本次核查时最早子目录为 202006，未补到所需的 2012 至 2015 年数据。不据此判断更早的离线档案不存在。
- 第一批使用 1,643 条较早训练经验。先按全时段和当前预测相似度各算一次过往收益，等权后按不同量名取最多七个事例。纸面例子只展示此前表现，不含本次读数。保留 395 个拟合和 367 个校准问题，两个时期使用同样的历史前缀。各执行一次独立提问和写词，重复输入按内容散列共享，物理 0、1 均为 3090。调用前检查 `ready_gpu.sh`。下列 `gpu` 为前文定义的函数。

```bash
for s in fit cal; do bash run.sh value_replytopic.py "$s" plan; done
gpu 0 value_replytopic.py fit draft
gpu 1 value_replysplit.py
for s in fit cal; do
  gpu 0 value_replytopic.py "$s" express
  bash run.sh value_replytopic.py "$s" seal
done
bash run.sh value_replymatch.py
```

### 用较早的保留规则估计后来一次查询值不值

在新增的精确目录里，原问题在 395 个拟合时点没有返回精确字段。这是限定在新目录及其词项匹配下的结论。重新提问后全部选择搜索。91 个有精确的字段，84 个拿到当时的值。改写改变 111 条输入文字，实际对应字段没有变化。对命中后都采用的离线计算，半布里尔累计改善 0.883，三种子平均净改对 −0.33。分母始终包括失败记录。休斯敦有 66 个问题明确问过去 24 小时，而当地气候报告记录本地日。没有为匹配这批问题放宽窗口限制。

本轮校准主比较事先固定为第二阶段真实反馈加写词 `true_words`。记录顺序如下。

1. 拟合段每个潜在问题保留相应的预测增量，未读取行动收益为零。在 1,643 条较早记录的可用部分，按增量对原概率第一名的方向分组。各组以原概率到新概率的向量为自变量，回归真实类别指示向量减原概率，系数截断到 [0,1]。少于 12 个有效读数保留原判。用这个冻结的取舍规则回放第二段每个问题，购买动作由加入取舍后的回报指导。加入原先验后按滚动决策参数计算实际会改对和改错多少次。
2. 对每个可执行请求，在后一段按完整样本、按预测分布相似性加权各算一次收益。半布里尔损失下降、净改对非负且至少 12 个有效更新时才有正价。两种价格的几何平均没有超过不搜的零收益就不买。对照用同一价格自动挑最优问题，同时给出同日购买结果。另有仅按较早记录排名的自动组，同日期且早段没有合格项目时使用本轮价格最高项。
3. 9B 用拟合后的 367 条机会各自决定是否修改主题，看到先前问题和具体拒答、历史上相似预测的实际得失、两个早期时段的测量量收益。相似样本数取开发时点数的平方根向上取整。展示的例子用同一份目录，同一顺序，分别给真实数字、隐藏数字和相反数。隐藏组仍看得到候选入列和可查状态，不能代表完全没用训练数据。例子来自分期开启全部读数的回放，数值为未收缩回报。最终是否执行按第二步包含取舍的回报决定。两套结果不得混称。
4. 再提问和独立写词组合成四格，按另一因素两水平等权分解每一步，另给交互和总差。在四格共同下单的日期重做分解，仍以全部 1,067 条为分母。全部下单和有读数才能配对的差异分开列出，后者用了命中结果，不能部署。遮掉读数仍保留问题、请求对象、日期、命中及归档信息，输出回退到强自动背景。延迟一小时的对照重新选取截止前合格版次，证券只使用向前移动等长的窗口。比较不允许保留、执行所有精确请求、主动停搜改自动、所有未执行机会补问等操作。
5. 比较旧两步组、旧两步组另加本次自主或自动请求。追加组使用预先生成的并行请求，未看旧两步的结果，未针对新起点重新拟合。旧两步的请求数要另计。全体结果均用配对时段自助法两万次，三个基础预测训练种子，块长 8，4 与 16 敏感性。33 项比较在同一组内校正，四格分解另行校正。反复看过的校准数据只用于训练研究。

```bash
bash run.sh value_replytrain.py plan
gpu 0 value_replytrain.py 0
gpu 1 value_replytrain.py 1
gpu 0 value_replytrain.py express
bash run.sh value_replytrain.py seal
bash run.sh value_replyorder.py --training
bash run.sh value_replyorder.py
bash run.sh value_replybank.py cal
bash run.sh value_replybank.py cal --lag=3600
bash run.sh value_replydecision.py cal
bash run.sh value_replydecision.py components
bash run.sh value_replydecision.py inference
```

### 识别出准确的对象后，究竟有没有增加净纠错

限定七项 1,067 个训练校准时点。相同任务与相同样本的所有结果保存在 `trials/replydecision/cal`。以下“追加”相对于各自原有的查询流水，原四步自动为 444 次，原两步自主另有 259 次。健康两项不追加，仍参与七项平均。

| 对照 | 追加请求 | 有返回 | 改概率 | 七项宏 F1 % | AUROC % |
|---|---:|---:|---:|---:|---:|
| 固定常规 | 0 | 0 | 0 | 75.812 | 85.493 |
| 强自动检索 | 0 | 0 | 0 | 77.242 | 86.229 |
| 强自动再按历史价检索 | 367 | 347 | 196 | 76.330 | 86.054 |
| 同日按历史价检索 | 6 | 5 | 5 | 77.116 | 86.214 |
| 第一次重问 | 5 | 4 | 4 | 77.242 | 86.229 |
| 真实反馈改题并写词 | 6 | 5 | 5 | 77.242 | 86.230 |
| 同样请求但遮掉读数 | 6 | 5 | 0 | 77.242 | 86.229 |
| 所有匹配问题均下单 | 201 | 192 | 82 | 77.019 | 86.206 |
| 所有匹配问题都下单且强制采用 | 201 | 192 | 192 | 76.985 | 86.174 |
| 原两步自主追加新问题 | 6 | 5 | 5 | 78.047 | 86.406 |
| 原两步自主追加同日按价检索 | 6 | 5 | 5 | 77.920 | 86.392 |

- 三组反馈共 1,101 次，全部选择提问，无格式错误或主动停搜。相对初次重问，真实反馈后满足准确匹配的从 113 条到 201 条。最终 166 条未匹配，195 条未获收益支持，6 条下单。真实反馈相对隐藏、反向分别有 76 和 35 条原始生成文本不同。对最终的 367 条，检索词改写没有改变下单对象。全体和四格共同下单的 5 个时点，选题、写词、交互作用和合计的宏 F1 增量均为 0。5 个有读数的订单都采纳，0 个时点改判。9B 从未主动放弃，不能声称模型学会了不搜。
- 真实反馈 77.242% ± 0.788，相对原强自动为 0.000，相对同日自动 +0.126，33 项内校正区间 [0.000, 0.499]，改对 1、改错 0，精确 p=1。差值来自同日自动增加错误。相对固定背景 +1.431 [−0.127, 3.464] 是原强自动已有的收益。相对额外按价全搜 +0.912 [0.061, 1.764]，该组比保持原判还差。原两步自主组追加后 F1 不变，仍为 78.047% ± 0.649。对照数据见 `diagnosis/contrast/replydecision/mechanism`，四格分解见 `dated_products/retry/results/cal/factor.csv`。
- 纽约 40 次请求都在问极低的降水门限，在较后一段出现概率误差增加。旧金山 38 次寻找已经学到根本不会采用的最新小时降水量。标普有 18 次类似，日经 36 次问结算涨跌，但后一时段采用这种信息净多错 1 次。模型生成问题时看到的是未收缩得分，执行时却使用经过筛选的实得回报，两者不一致。

### 把较早的回答放在此刻的预测上，核对能否纠错

在拟合后段的 395 个可问时点，按前段价格主动选第一名。纽约 54 次都找同一雾况，休斯敦 90 次也都问当地同一雾况，旧金山 60 次问同一气压趋势。原方法看起来依据预测变化，实际选题接近固定。另一个问题是 9B 收到的回报和执行回报不同。

1. 仍然执行相同的买后回退规则。把历史观测引起的有界变化分别作用于当期三个训练种子的预测，按各自当期的宏 F1 决策参数检验能否改判。历史答案可能影响的方向、强度和后续处理全部按当期的原预测计算。小于等于原执行规则容差的改变计作零，用单元测试逐项对账。第一次程序检查发现概率运算内层容差比外层小，在尚未产生有效结果前作了修正。
2. 过去同一问题的真实结果指示向量减去当时原概率，按预测分布的相似权重居中，记为 r。试算改变概率 d 时，用 r 与 d 的内积减去 d 平方范数的一半估计信息收益。预计能纠正几个决策则用当期先验加 r，在投影改判前后对应类别上取差。r 是历史误差项，不能当成真实概率。每项分别在训练种子和历史时点上求均值。估计至少有十二次有效采用且两项均大于沿用的数值容差时，才用它们的几何平均作为优先级，零收益对应维持原状。估计依赖历史可迁移性，不能把它当作精确的反事实结论。
3. 在晚一段拟合样本的前 40% 建立初始收益记录，再逐批前推，每批只用已成熟记录。五个可查任务有 609 个后续时点，其中 246 个此前允许的机会。按历史平均价取 246 次，净多错 6.33，半布里尔收益合计 −0.987。新方法按此刻的决策重算，执行 143 次，140 次有读数，采用 120 次，46 个时点有种子改判。平均净改对 0.67，半布里尔收益 −0.212，其中标普 −0.886。纽约、旧金山、休斯敦分别用了 14、2、15 种量。有效性没有得到确认，净改对数以三个种子各自的分类差均值计。
4. 再次提问时同时展示当前问题、候选的预计收益与拟合阶段同一任务此前真实执行记录。候选目录仍可自行查找，摘要最多展示六个不同的量名、两个旧价的备选和之前的匹配项。隐藏与反转只作用于得分，不改变摘要的名单和顺序。查看当日答案前，367 个可问时点有 155 个至少存在一个正价量，212 个没有。主动停搜、未匹配、收益不足和下单未命中要分开统计。
5. 主比较沿用真实反馈后写词。加入只按本轮估计、只按上期估计且同日、显式放弃改为自动、所有不购买改自动、共同存在正价时自主提案补充自动等对照。新组仍复用相同的接收规则、对照组与输入。预先检查新的价格设定和先前的价格表互不覆盖。仅将新的日程中的查询计为实际使用。当前读数和一小时延迟各自保存一份无标签增量，校验上轮的输出完全一致。主组 40 个差值作同组区间校正。选题及写词采用与上一轮相同的四格分解。原样本反复用于研究，不用于证实可靠的独立优势。

```bash
bash run.sh value_replymargin.py
bash run.sh value_marginledger.py
bash run.sh value_marginfeedback.py plan
gpu 0 value_marginfeedback.py 0
gpu 1 value_marginfeedback.py 1
gpu 0 value_marginfeedback.py express
bash run.sh value_marginfeedback.py seal
bash run.sh value_marginorder.py
bash run.sh value_marginanalysis.py cal
bash run.sh value_marginanalysis.py components
bash run.sh value_marginanalysis.py inference
```

### 让价格反映当次边界后的 9B 决策

两种次序分别检查查询和改写。三个反馈条件各 367 次，均未明确提出停止，格式失败为零。真实反馈中 159 次未匹配，181 次没有正价，27 次实际下单。122 个有多个正价量的时点中下单 25 次，33 个仅有一个正价量的时点下单 2 次。另 212 个没有正价量。下单有 17 次与自动同项。实际 27 次都有返回，7 次保留原预测，20 次改概率。

| 1,067 个原训练期校准样本 | 额外查询 | 宏 F1 % | AUROC % |
|---|---:|---:|---:|
| 强自动保持 | 0 | 77.242 | 86.229 |
| 本轮自动按价 | 155 | 77.091 | 86.267 |
| 自动同日 | 27 | 77.212 | 86.247 |
| 原先初问 | 0 | 77.242 | 86.229 |
| 用上一轮的真实反馈问题 | 4 | 77.327 | 86.232 |
| 隐去本轮反馈 | 8 | 77.217 | 86.232 |
| 本轮反向反馈 | 13 | 77.235 | 86.229 |
| 本轮真实反馈 | 27 | 77.296 | 86.263 |
| 本轮再改写 | 27 | 77.296 | 86.263 |
| 放开价格要求 | 208 | 77.332 | 86.290 |
| 原两步自主再加本次请求 | 27 | 78.021 | 86.434 |

三种子宏 F1 为 77.003%、78.289%、76.595%，均值 77.296% ± 0.884。比强自动 +0.053 个百分点，组内校正 [−0.405, 0.569]，多数表决改对 2、改错 1，精确 p=1。比同日自动 +0.084 [0, 0.456]，差异只发生在一个训练种子，多数表决没有纠错。真实反馈与原先初问组合的选题项 +0.053 [−0.359, 0.514]，改写项 0。初问没有实际请求，不能分离出纯粹选题的影响。与上一轮真实反馈问题相比 −0.031 [−0.268, 0.215]。附加到原两步自主后 −0.026 [−0.579, 0.554]。不支持替换。明细在 `trials/marginorder/cal` 和 `diagnosis/contrast/marginorder/mechanism`。

### 直接训练 9B 比较查询与停搜

上一次的真实反馈、隐去反馈、反向反馈均没有模型主动选择停搜。新实验 `actiontrained` 在问之前就加入有监督的停搜动作，把一次问题和不查比较。只在改变提问策略时做学习，接收答案时仍复用原来的方向和幅度规则。

1. 取当期历史能给出正价的量、旧单价最优的正价量、原 9B 自拟问题确切对应的量，去掉重复项。保留所有候选，候选集仍然受到可用历史资料范围限制。回放拟合后段 246 个有选项时点的 1,400 个问题。每一项都按当时能得到的回答执行，记录是否会保留原判和净收益，不把当前回报放入事前提示。以损失减少为准，504 正、350 零、546 负。全体较早时点用于学习收益和基线，每个选择时点只占一份权重。较早时钟可用 145 个时点的 766 个问题，较晚时钟用 246 个时点全部 1,400 个问题，均要求结果严格早于预测期。校准期有 367 个可询问时点和 1,347 个候选，七任务仍以全部 1,067 个样本计分。
2. 分别询问 A 是查询、B 是停搜和互换的次序。只读取两个字母的分数，不做自由续写。完整问题和隐去问题两组分别运行一次 9B 冻结前向，保存最后一层前馈网络输出投影前的向量和残差。隐去组移除候选问题名、资料描述和原提案，仍保留此前的提问、原预测、收益统计及候选集。它可以从上下文间接辨识材料。每个训练种子各自更新最后一层输出投影的低秩参数。用直接带入模型的前向与缓存重算对账。
3. 主训练目标为相对不查的半布里尔收益，按早期均方根缩放。让查询相对停搜的对数分差变化逼近该值，两个次序各占一半。每批两个时点，秩 8，学习率 0.0002，训练三轮，权重衰减 0.01，梯度上限 1。三个训练种子为 2022、2024 和 2026。候选的两种次序分数取均值，最高分不大于零则停止。另训净纠错、时点内部打乱回报及隐去问题的对照，并与未训练 9B、只看数字的岭回归和原先的两种定价比较。单候选时点内的打乱不会改变监督信号。
4. 每个种子分别预约查询，冻结后读资料。对照包括要求全部查询、各自停搜、与主组同日同次数、遮蔽回答、全部强制采用、延迟一小时和接入原先的两步搜索。要求旧两种定价和旧模型问题的逐样本概率、分类、查询、是否有回复及幅度完全重现。只比较都命中的组作为诊断。只移除单独来自原问题的候选仍保留原提案上下文，这不能分离完整的生成词作用。训练组的先验来自同一强自动预测，新查询次数另计，查询前枚举与评分的额外计算也单列。共 39 组，声明 39 个成对差值，使用同样本时间块区间。区间校正只覆盖本轮，反复使用校准阶段的数据无法证明独立泛化。

```bash
bash run.sh value_actionmarket.py
bash run.sh value_actioncredit.py
gpu 0 value_actionencode.py full
gpu 1 value_actionencode.py anonymous
gpu 0 value_actionfit.py full
gpu 1 value_actionfit.py anonymous
bash run.sh value_actionplan.py
bash run.sh value_actionreview.py cal
bash run.sh value_actionreview.py inference
```

### 读到回答后让同一个 9B 学习保留原预测

这组干预预先独立于停搜收益评分。先登记谁可以查什么，再判断已查到的具体量要不要采用。拟合期的 1,400 条候选有 1,370 条实际可修正。若全部更新，687 条改善概率损失，683 条使其变差。原方向规则拦截 320 条，若放行，按各候选直接相加，半布里尔收益 −2.411，净改对 −5.33。已放行的 1,050 条按原强度合计收益 −1.519，净改对 −6。多个问题可能属于同一天，直接相加只诊断学习信号，不能据此报告模型效果。

- 保持上一阶段在回答前给出的请求。只接受有据可查、可用时刻早于截止线、并会改变概率的回答。原始数值、对应资料、发布时间及拟合时点记录可追溯。未取到或原变动为零时都保持原判。一个训练样本只包含当时的公开读数、原概率和有界更新后的候选概率及决策，训练目标单列。三个原种子的决策数只用于描述这两项候选。按当时可用的规则，给出过去同方向更新可采纳的比例，不用校准期反馈。
- 让 9B 在完全应用有界更新和逐位保留原预测之间选择。两种次序分别执行，主模型使用相对未训练模型的两次分差变化均值，大于零才接受。训练目标是训练期的实际半布里尔损失下降量。较早和较晚检查点分别有 139 和 240 个训练时点，对应 744 和 1,370 个候选。三个种子及超参数沿用上一项。后验版本只在请求完成后才可看到答案。校准期用于离线消融的 1,256 条有效回答，和无回报的机会一起计入各自分配的全量样本。
- 另一组保留两种预测方案、原判断、历史可用比例和上下文，隐藏原读数、量名、资料描述以及时间差。它仍会看见读数产生的预测变动，用来衡量额外语义。完全遮蔽返回及衍生量须退回原概率，与此组不同。对照还包括未训练 9B、同日内打乱收益、改用净改对数、只看数值的岭回归、原方向规则与强制采用。
- 主比较是训练停搜后也训练保留，分别对固定常规、强自动、原两步检索、只训练停搜的版本、同日同次数按价自动且也训练保留。额外核对同日历史价、未训练、自拟问题、强制查和去掉选择内容控制。把更换查询与更换采用规则作交叉实验。无条件取用多个备选只是离线构建监督和比较的开销。部署时只能看到实际下单的一项。两阶段分别训练，决策共享同一份基础预测，预期收益仍由既有采用规则给出，不能将其表述为端到端联合最优。

```bash
bash run.sh value_acceptance.py
bash run.sh value_postfit.py preflight
gpu 0 value_postfit.py capture answer
gpu 1 value_postfit.py capture proposal
gpu 0 value_postfit.py train answer
gpu 1 value_postfit.py train proposal
```

### 停搜回报的实际作用

两个次序下的完整提问和隐去问题各 5,494 次前向，分别处理约 306 万和 277 万输入词元，耗时 1,324 和 1,220 秒。各训练 18 个低秩版本，每种约 54 秒。与直接运行低秩参数的对账样例最大差约 0.000023。下表右侧为主组减去各对照的宏 F1 百分点和本轮 39 个差值同时校正的 95% 区间，主块长 8。新增请求均从原强自动的 444 次基础请求之后算起。停搜组对固定常规的比较还包含强自动提供的资料，不能全归功于本轮训练。

| 1,067 个校准时点 | 新增请求均数 | 宏 F1 % | AUROC % | 主组减对照 |
|---|---:|---:|---:|---:|
| 固定常规 | 不适用 | 75.812 | 85.493 | +1.525 [−0.111, 3.558] |
| 强自动 | 0 | 77.242 | 86.229 | +0.094 [−0.291, 0.554] |
| 本轮按价自动 | 155 | 77.091 | 86.267 | +0.245 [−0.838, 1.435] |
| 同日按价自动 | 150.67 | 77.091 | 86.198 | +0.246 [−0.277, 0.804] |
| 同日旧价自动 | 150.67 | 76.610 | 86.165 | +0.727 [0.244, 1.320] |
| 未训 9B | 93 | 77.448 | 86.307 | −0.112 [−0.714, 0.463] |
| 同日未训 9B | 150.67 | 77.322 | 86.299 | +0.014 [−0.416, 0.473] |
| 打乱反馈 | 144.33 | 77.416 | 86.276 | −0.079 [−0.362, 0.271] |
| 同日打乱反馈 | 150.67 | 77.385 | 86.266 | −0.049 [−0.335, 0.294] |
| 同日隐去问题描述 | 150.67 | 77.078 | 86.289 | +0.258 [−0.487, 0.934] |
| 移除纯自拟候选 | 146.33 | 77.347 | 86.249 | −0.010 [−0.169, 0.189] |
| 取消停搜 | 367 | 77.040 | 86.179 | +0.297 [−0.661, 1.301] |
| 有效回答直接采用 | 150.67 | 77.043 | 86.095 | +0.293 [−0.163, 0.853] |
| 遮蔽回答 | 150.67 | 77.242 | 86.229 | +0.094 [−0.291, 0.554] |
| 训练停搜 | 150.67 | 77.336 | 86.261 | — |

主组三种子宏 F1 为 77.012%、78.437%、76.560%，均值 77.336% ± 0.979。平均请求 150.67 次，未返回 11.67，保留 66.33，改概率 72.67，改分类 8。与同日按价自动请求同一个量 70 次，两侧都有返回 132.67 次，分类不同 9.67 次。多数票相对强自动改对 2、改错 5，精确 p=0.453，相对同日按价改对 5、改错 6，p=1。块长 4 和 16 时对同日按价的校正区间分别为 [−0.275, 0.809]、[−0.282, 0.764]。两边都有返回时单独替换的全样本诊断为 +0.188 [−0.236, 0.675]。只有对旧价的优势较明确。原两步自主再加新步骤得 78.086%，对原两步 78.047% 为 +0.038 [−0.441, 0.614]，对原两步补同日按价为 +0.457 [−0.213, 1.217]。暂不替换。

| 训练停搜 | 宏 F1 % | κ | 平衡准确率 % | AUROC % | 强自动 F1 % | 同日按价 F1 % |
|---|---:|---:|---:|---:|---:|---:|
| 纽约 | 74.047 | 0.485 | 77.64 | 84.15 | 74.526 | 73.923 |
| 旧金山 | 87.111 | 0.742 | 88.12 | 89.86 | 87.111 | 86.663 |
| 休斯敦 | 80.466 | 0.611 | 79.79 | 85.66 | 79.689 | 79.720 |
| 标普 | 46.650 | 0.304 | 47.94 | 67.02 | 46.650 | 46.608 |
| 日经 | 64.814 | 0.423 | 60.45 | 79.71 | 64.453 | 64.453 |
| 死亡率 | 89.593 | 0.792 | 89.47 | 97.42 | 89.593 | 89.593 |
| 阳性率 | 98.674 | 0.974 | 98.85 | 100.00 | 98.674 | 98.674 |

分析训练诊断时，标准化零输出参考损失为 1。完整问题组每轮训练中的均值约为 1.007、1.004、1.005，打乱为 1.006、1.003、1.006。这是参数随小批更新时的在线损失，不能用作最终训练集拟合优度。三个种子在 367 个时点各请求 195、74、183 次，共同请求仅 56 次且三者所选从无完全一致。较高宏 F1 不能证实学会了查询。拟合期 246 个候选组中有 166 组能选多项，149 组收益有差异，73 组同时包含正负收益。按每组同权，组内收益方差占总均方的 21.8%。对净纠错数，70 组有差异，仅 5 组同时包含净改对和净改错。区分当日共同风险和选具体问题的差异，是进一步检验的方向。表格和明细在 `trials/actiontrained/cal`、`diagnosis/contrast/actiontrained/mechanism`、`dated_products/retry/margin/learning_r8_lr2e4_bs2_tok48_s2022-26/experiments`。

### 读后保留的配对流程

检验 `trainedkeep` 的 48 组预测，预先记录 52 个成对差值。保持 `actiontrained` 的每个日期、种子和请求不变，只有已收到的那项可以影响这个时点。只要拒绝或没有返回，原预测的概率和类别都要逐项一致。收益按时间顺序和同日各候选一共一份权重估计。每种策略的有效请求、保持和修正次数见 `adoption/paired/counts.csv`。

```bash
bash run.sh value_postreview.py cal
bash run.sh value_postreview.py inference
```

### 分开学习是否查与同一天哪个问题更有用

三种子多数时候未形成同一选择，且打乱收益影响很小。用相同的 9B 缓存检验这一机制，不重新向模型提问。每个训练种子分别从当时基线与已执行的更新重建真实半布里尔收益，均值必须与先前的回报逐项一致。拟合过程用确定性的核岭回归，没有增加生成种子。

把每个时点的所有候选收益均值作为共同的查询机会，把每个候选相对均值的收益作为提问差异。两个次序的 9B 最终残差向量相加和相减后分别归一化，两个内积核等权。第一部分只用各时点的平均表示，第二部分对向量和收益同时减掉同日均值。各时点总权为一，在此前的训练时段内把各核的加权平均对角线归一，惩罚为一。评价时两部分相加，候选最高值仍非正就不查。设未拆分、同日内打乱收益、隐藏问题、只用先验统计、只看同任务同字段编号、按价和强制查询等对照。去掉纯自拟候选一项使用已有估计，未重新计算候选组均值。

拟合后段各任务分别用前 60% 的日期预测下一段 20%，再用当时已成熟的记录预测最后 20%。同时严格排除截止时点以后的跨任务收益。共 101 个时点、544 个候选。时点项均方误差比零输出增加 5.2%，同日项增加约 0.2%。只用数值分别减少 4.1% 和 3.2%。按同日是否分开估计对 9B 整体收益的影响还要用全样本预测检查。不能单看这两个数认定已学会选择。校准阶段另保留 38 组，声明 45 个配对差值，接收条件不变。完整方法 `separate`、按价同日 `same_day_automatic` 和未拆分 `combined` 均预先登记。固定常规和原强自动始终使用全部样本。

```bash
bash run.sh value_offerspace.py
bash run.sh value_daycontrast.py development
bash run.sh value_querysplit.py development
bash run.sh value_daycontrast.py reserved
bash run.sh value_querysplit.py reserved
bash run.sh value_splitreview.py cal
bash run.sh value_splitreview.py inference
```

### 一致性提高后，准确率变化如何

三个种子各请求 238、283、267 次。在 229 个三者共同查询的时点中，195 个问题相同。分类表现未随之一同改善。主组平均多查 262.67 次，未返回 7.33，原样保留 129.33，采用 126。1,067 条校准样本的三种子宏 F1 分别为 76.271%、77.904%、76.265%，均值 76.813% ± 0.944。AUROC 为 86.164%。多数票对强自动改对 3、改错 10，精确 p=0.092。对同日自动改对 7、改错 10，p=0.629。

| 对照 | 宏 F1 % | 主组减对照，百分点及 45 项同时区间 |
|---|---:|---:|
| 强自动 | 77.242 | −0.429 [−1.294, 0.389] |
| 同日自动 | 76.734 | +0.080 [−0.998, 1.341] |
| 同日打乱回报 | 76.759 | +0.054 [−0.927, 0.898] |
| 同日隐去问题 | 77.145 | −0.332 [−1.513, 0.890] |
| 不拆分收益 | 77.202 | −0.389 [−1.216, 0.197] |
| 只看历史数值 | 77.201 | −0.388 [−1.480, 0.947] |
| 原训练停搜 | 77.336 | −0.523 [−1.275, 0.184] |
| 未训练 9B | 77.448 | −0.635 [−1.634, 0.289] |

原两步自主上叠加本策略得 77.511%，对原两步 −0.537 [−1.424, 0.201]。不采用。逐任务与各块长明细分别在 `trials/daycontrast/cal` 和 `diagnosis/contrast/daycontrast/mechanism`。这里用的残差来自判断是否查询的最后一次前向，无法推出换用其他表示也学不到收益。

### 训练保留是否比原有规则好

两组读后比较共 5,252 条完整提示、5,154 条隐去信息提示，分别用时约 1,278 秒和 1,101 秒。各组的 18 个参数版本分别共用约 51 秒，直接前向对账样例的差为零。完整提示在两次颠倒次序后给出同号采纳判断的比例约为 35.6%，零分按保留计。参照分数大幅波动时接近零的平均值可能改变决策，应同时看次序稳定性。

| 1,067 个校准样本 | 宏 F1 % | AUROC % | 同时训练停搜和保留减去该行，百分点及 52 项同时区间 |
|---|---:|---:|---:|
| 固定常规 | 75.812 | 85.493 | +1.355 [−0.319, 3.470] |
| 强自动 | 77.242 | 86.229 | −0.076 [−0.549, 0.437] |
| 原两步自主 | 78.047 | 86.406 | −0.881 [−1.980, −0.044] |
| 同日按价问，采用同一 9B 读后规则 | 77.074 | 86.175 | +0.093 [−0.287, 0.543] |
| 按价自行停搜，采用同一 9B 读后规则 | 77.271 | 86.229 | −0.105 [−0.536, 0.301] |
| 只训练停搜，采用旧规则 | 77.336 | 86.261 | −0.170 [−0.710, 0.244] |
| 同问题，读后强制采用 | 77.043 | 86.095 | +0.123 [−0.293, 0.593] |
| 同问题，未训练的 9B 判断是否采用 | 77.385 | 86.100 | −0.218 [−0.746, 0.310] |
| 同问题，只给预测方案等信息 | 77.197 | 86.161 | −0.031 [−0.376, 0.349] |
| 同问题，读后训练回报打乱 | 77.222 | 86.115 | −0.055 [−0.294, 0.231] |
| 停搜和保留均训练 | 77.166 | 86.207 | — |

三种子宏 F1 为 76.625%、78.296%、76.578%，均值 77.166% ± 0.979。平均 150.67 次请求、11.67 次未返回、46.33 次收到后保持、92.67 次修改概率、7.33 次改类。同日按价为 15、57.33、78.33 和 10 次。对同日自动和旧读后规则多数票均改对 4、改错 4，精确 p 均为 1。对强自动改对 1、改错 4，p=0.375。对取消停搜为 +0.005 [−0.449, 0.699]，对移除纯自拟候选为 +0.043 [−0.116, 0.297]。均不支持替换。逐任务与各块长明细见 `trials/trainedkeep/cal`、`diagnosis/contrast/trainedkeep/mechanism`。

### 从实际未回答的问题增加可查资料

上轮拟合后段 246 个不同提问时点，按每个样本首次提出的问题计。休斯敦 66 次中有 46 次问本地气候公报过去 24 小时里排除小雨后的情况，日经 29 次中 20 次问日结算和持仓量变化，标普 72 次中 12 次问最近一期期货结算价。不能把不同量混为一种命中。先只扩展目录，完全保留旧查询的成败。

- [IEM 逐次观测](https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS)按[现象报码](https://www.weather.gov/media/zse/metar_decode_key.pdf)拆解，使用 51 站中 2,348,173 条可核实的原始观测。隔离重构 4,772、改报等 704、时间不一致 49、其他 2。滚动窗口每小时格至少一条，截止前留 30 分钟，敏感性再多留 60 分钟。一个格出现多次只算一次，混合与冻雨另计，忽略附近和备注。较原来每格只保留最新一条，在 24 格均有观测时，KNYC 1,080 个时点里另发现 63 次至少有一次中雨或大雨报码，KIAH 为 40/1,040，KSFO 为 11/1,073。这里是计数检查，不能用机场记录回答本地气候公报所印的日值，也不能用观测推回预报。WPC 部分[概率降水产品上线时间](https://www.weather.gov/media/notification/pdfs/scn15-37pqpf.pdf)为 2015 年 7 月，老的等值线不能解释为概率。
- [CFTC 历史压缩包](https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm)的 2019 至 2021 年金融期货周报共 7,466 行。仅保留 2019 年 4 月后、逐项通过同合约单位、多空两侧恒等式和周变化核验的七个品种，每种 143 对。按[历史发布安排](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm)并避开[早期积压](https://www.cftc.gov/PressRoom/PressReleases/7864-19)，保守假定报告日后 8 日可用，另延至 15 日。年度汇编可能修订，无原始到达时间，须单列去除后的结果。周报不提供日结价，也无法回答盘中变化。仅在明确另问周度持仓时使用。原文及散列保留在本地。
- 这一步只有资料校验和问题诊断，没有重新推理、评分或新增效应估计。逐次观测重建用时 52 秒。保留按站、版次、原始行、起止位置的追溯关系。

```bash
bash run.sh value_positionfiles.py
bash run.sh value_positionledger.py
bash run.sh value_rainhours.py
bash run.sh test_release_library.py
```

### 395 次历史问题的真实回放

只回放原训练期 1,105 个较后拟合时点里真正被提问的 395 个。前述 246 个是还能进入后续出价表的部分，不能作为完整分母。其余时点的增量为零。在原 525 项上直接读旧轨迹，只对新增读数及真实双量问题拟合新响应。合计 1,332 个可检验的任务和问题组合。数目包含相关和重复读数。联合量限同报告、同产品、同窗口，缺一则拒绝。新增的 30 分钟量价相关系数用成交量加一后取对数，原问题只说原始量的四条从旧匹配中剔除。日经按同一合约两张日表求持仓与结算的两个原始差值。日经未指定时段的“持仓相对结算变化”按目录的日表解释，并另列单独贡献。CFTC 周报没有拿来补日表。

- 在较早 1,643 条中留前部起步。每批按当时已成熟的数据计算增量。先冻结较早阶段分方向的保留系数，再回放后一段。原询问和改写各 395 条，一一匹配到同一字段。111 条文字不同，新增的可用信息完全一样。旧登记表 91 次可解析，其中拿到读数 84 次。新规则 128 次可解析、121 次拿到读数、72 次有读数仍保持、49 次调整、19 次至少一训练种子改判。记者会全文等不能在这个仅数值问题的目录中得到回答。
- 联查原始持仓和日结变化共 32 条全部有读数，全部被保留规则拒绝。强制采用时累计半布里尔损失增加 0.056，三种子平均净多错 0.33 条。WPC 联查达标与距离共 5 条、采用 4 条、没有改类，累计损失增加 0.197。时间窗分配以实际预测时钟为准。第一版时钟预检误将“接下来”一律当作窗口不符，诊断表 `requests.csv` 作废。改正后逐时点检查目标起点，采用 `requests_clock.csv`。较后拟合段三个天气任务均以当前时钟起算。
- 对全 395 条，强制用有读数的回答时半布里尔累计减少 0.447，但三种子平均净多错 1。采用较早的方向保留规则后累计减少 0.267，平均净改对 0.67 条。新资料单独取新增的四类共 41 次解析，净多错 0.33 条。此处是训练诊断，不能从分类计数推得宏 F1 提点。
- 提前量对照固定问题和预测增量，只改变保留规则能看见的早期经验。三地各 210 个已按时间回放的早期时点，只有 99、103、91 条提前量和后段相同。限同提前量后，天气三项合计的增益由 +0.145 变为 −0.039，净改对由 0 到 −0.67。用同样的早期表直接挑第一名，在同 395 次机会共净多错 8 条。此处是早期估价的额外行动，相同起点仍含强自动，不作为正式的自动基线替换。自动挑选经常整段时间反复问同一个量，选出的强项随后失效。保留合并经验，不采纳提前量单独训练。
- 全部不需要新 9B 推理。新增响应顺序计算 7 秒，提前量比较约 3 秒。诊断结果位于 `release_library/replayed`。保留所有负结果，不用其余验证和测试标签调参。

```bash
bash run.sh value_releaseanswers.py development
bash run.sh value_releasegain.py
bash run.sh value_releaseauditseq.py
bash run.sh value_leadfeedback.py
bash run.sh test_release_answers.py
```

### 实际问过的记者会和市场问题

按[2019](https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm)、[2020](https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm)和[2021](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)的官方会议索引，只取明确链接的记者会逐字稿。校验每一页日期、页码、记者会名称和最终版标记。25 份 PDF 共 646 页，保留 1,262,143 个清洗后字符，另从已有正文索引取 32 份公开讲稿。记者会日期、网页应答的文件修改时间、PDF 创建和修改时间分别存储，取后三者最晚者再延迟一天，只有严格早于当前时钟才开放。另外再延迟一周对照。最终稿的首次公开时间不能由元数据精确证明。以[2020 年 4 月 29 日那场](https://www.federalreserve.gov/mediacenter/files/FOMCpresconf20200429.pdf)为例，这个文件的修改信息是 5 月 14 日。模型无权在开会当天读到它。

原 395 次问题中 21 次问到 Powell 的逐字稿。16 次能给出完整记者会档案，只涉及 4 份不同文本，会议距请求的中位数 33.67 天。额外延时一周仍为 16 次、4 份，间隔中位数 48.17 天。4 次仅有讲稿，1 次要求实时逐字稿，均不计。这是全文可查性，不能据此推断正文肯定存在所问的观点，也不能把完整正文和实时消息混用。

按[研究窗口开始前的公开行业基金清单](https://www.sec.gov/Archives/edgar/data/1064641/000119312519019003/d685543d485bpos.htm)，在[固定版本分钟档](https://huggingface.co/datasets/syncster-data/historical-market-data/tree/eff0dac55d843b3b83caec819efa213021a3e3e5)补 11 只行业基金和 ES、NQ 两条连续期货。传输采用目录和大文件独立连接及分片校验，失败后只续传缺少的分片。两次抓取的参数和来源版本一致。使用截止 2020 年的两个时制下的五分钟价格变化与独立快照交叉校时。能够同品种比较的 6 个序列中每个都是零偏移相关最高，其他 7 个行业基金沿用同表时钟。使用在收盘前 20 分钟结束的窗口，额外提前 60 分钟作敏感性比较。只用日内点差和活动度，连续合约不能回答指定到期合约的结算、持仓和实时订单簿。来源可能事后调整。两项金融均有 680 个非起步时点，行业基金可查 679 个、期货可查 680 个。最初整段时钟要求所有记录均能匹配，会因 62 条起步记录而排除整个服务。后续按时钟逐条左连接，起步记录不补值，已建气象索引保持原散列。

### 按日重用的群体查询

生成新特征已有 [CAAFE](https://arxiv.org/abs/2305.03403)、[FeatLLM](https://arxiv.org/abs/2404.09491)，用语言模型探索因子已有 [AlphaAgent](https://arxiv.org/abs/2502.16789)。这轮考察更具体的问题。在同日同一份开放公告或行情表里，模型能否通过定义要找的**一组相符记录**、分母和统计量，使只有一个读数的请求优于同等预算的机械筛选。需要分清多行返回的成本、自动选题、写具体条件、选择放弃、读后采纳和实际收益的作用。不能把生成条件本身作为创新已成立的证据。

同一聚合语法用于所有任务。新闻按正文中任意词的实际出现次数检索，词语共现只限一份文件内，不据此证明事件真的发生。数值表按同一截止时间、地区和生效期取记录。允许至多三个比较并且可以统计比例、平均、极值、极差和标准差。一个时点有可观察记录但没有一行满足，比例为零。没有可观察分母时没有返回。对数金额等名称以 `value_asksets.py` 中的单位为准。对照还要保留服务、时点、扫描条目数及未命中。仅通过白名单解释器执行表达式，动态生成的文字不能作为通用程序执行。

1. 五类资料在已结算的最早前缀中按实际可见性开放，原负对照不训练。初始提问不使用反馈。讲明预测目标、常规资料、相互混淆的类别和候选档案的度量含义，允许放弃。每组候选分别询问普遍程度、强异常及分化。气象 54 项、金融 108 项、阳性率 6 项。这是离线候选生成量。
2. 在物理 0 号 3090 上，168 个初始选题提示，105 次停止。其余 63 条只需再生成 47 条去重的检索条件。最初严格语法成功 37 条、其余 26 条不符。以 `release_library/tests/initial.csv` 为准。运行日志里通用关键词格式检查不认识该专用表达式，不用其状态统计代替实际解析。
3. 所有结果都是原训练期实验，审批边界和指标沿用开头的约定。以下命令中的 GPU 对应本机物理 0 号 RTX 3090，需先检查空闲情况。首次数据收集后加 `--offline` 可仅校验本地文件。

```bash
bash run.sh value_pressfiles.py
bash run.sh value_confarchive.py
bash run.sh value_confrequests.py
bash run.sh value_industryfiles.py
bash run.sh value_industryclock.py
bash run.sh value_eventrows.py
bash run.sh value_eventjoin.py
bash run.sh value_asksets.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_asksets.py topic --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_setwords.py write --physical=0
bash run.sh value_setwords.py seal
bash run.sh test_setquery.py
```

### 把早期表现交还给提问者

第一轮可通过无歧义的表面语法转换恢复 15 次。仅处理指示函数的平均数、额外常数 1 和最外层括号等值写法，不猜漏字和字段。52 次有可执行问题，按任务去重为 32 条。另按每项任务最早一段的词频和测量分位点构建机械问题，包括词频、阈值、均值、极值和离散程度，共用 1903 条去重记录。已生成的每条查询只重放一次并存储，早期共有 946 个已结算时点提供回报。

三组第二轮都看到同一题目的初版和最多四个同来源例子，均能看见返回覆盖、是否有足够历史计算修正、读数分位数。第一组给出每个问题的实际概率损失改善与改对、改错数。第二组隐藏这三类显式得失。第三组在各自的资料来源内循环错配得失，不移动问题、覆盖和分位数。例子先按可用性过滤再固定种子抽样。能否估算修正间接受历史影响，隐藏组仅消融显式结果。每个条件都可以拒绝提问。没有改变 9B 参数，属于使用历史结果修订问题。

给同一选题另做一个直接翻译对照，使用本地 Qwen3-Embedding-0.6B 在同一服务的机械问题中选最相似的一条。它不执行 9B 写出的查询。方向与缩放只由早期历史决定。然后在更晚的拟合时点上重放，实验账本记录有效读数、可用于调整、实际采纳和翻转，拟合样本不能重复当作独立检验。所有重放都要满足该批之前的最后结算时间严格早于本批首个查询时间。不得将探查全部问题的训练预算写成部署成本。

```bash
bash run.sh value_sethistory.py
bash run.sh value_setrevise.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_setrevise.py topic --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_setrevise.py write --physical=0
bash run.sh value_setrevise.py seal
bash run.sh value_setledger.py prefix
bash run.sh value_setledger.py forward
bash run.sh value_setdirect.py build
CUDA_VISIBLE_DEVICES=2 bash run.sh value_setdirect.py encode --physical=0
bash run.sh value_setdirect.py pair
bash run.sh test_sethistory.py
```

### 对同一天同一批记录，模型写出的条件是否有用

三组各提 168 次，依次有 37、32、38 次停止，3、1、0 次选题格式无效。剩下的 393 次委托在组内、组间共享相同提示。第二步拒绝 5、4、7 次，表达式校验未通过 75、84、74 次。最终各有 48、47、49 次可执行，按任务去重为 42、41、41 条。按忽略大小写、空格、尾句号核查，可执行的 144 次中有 72 次第一步已经说出了相同的表达式，真实反馈 24/48 次。不能把第一步概括成单纯的选题。新查询只补算了去重后 58 条，合计 1961 条。每个时点看过哪些材料只用于评价，不为事前排序提供当日命中、词频或收益。

拟合后段先按早期未缩放损失比较各个问题与放弃，在原预测附近和总体都通过才申请。执行前冻结是否查询，等分时按提案顺序选。读取后按早期拟合的历史系数计算缩放。六项允许选择的任务上，原强自动 70.712%，有显式反馈 70.287%，机械追加 70.093%，同日同服务机械追加 70.596%。校准时使用后段执行历史重新计价，保留早期缩放。每段均使用全体样本，拒绝和没有合适规则的任务保留原预测。机械日程自行决定是否查。匹配日程可在没有正价问题时依然请求，不强制采纳。直接翻译使用当日真实问题对应的机械读数，一条规则来自多个主题时取第一个主题。

| 1,067 个训练期校准时点 | 七项等权宏 F1 % | AUROC % | 追加查询 | 主组减本行，百分点及 16 对比较同时区间 |
|---|---:|---:|---:|---|
| 固定常规 | 75.812 | 85.493 | 0 | +1.410 [−0.078, 3.289] |
| 原强自动 | 77.242 | 86.229 | 0 | −0.020 [−0.276, 0.162] |
| 机械追加 | 76.978 | 86.404 | 369 | +0.244 [−0.559, 1.129] |
| 同日同服务机械追加 | 77.169 | 86.266 | 82 | +0.053 [−0.370, 0.430] |
| 同日同选题直接翻译 | 77.298 | 86.281 | 82 | −0.076 [−0.686, 0.443] |
| 初版题目写查询 | 77.275 | 86.234 | 188 | −0.053 [−0.319, 0.164] |
| 隐藏显式反馈 | 77.119 | 86.235 | 130 | +0.103 [0, 0.417] |
| 互换显式反馈 | 77.302 | 86.230 | 255 | −0.080 [−0.458, 0.175] |
| 每次有可执行题就查 | 76.860 | 86.171 | 826 | +0.362 [−0.275, 1.174] |
| 读取后禁止拒绝 | 77.148 | 86.257 | 82 | +0.074 [−0.106, 0.328] |
| 真实反馈后写查询 | 77.222 ± 0.857 | 86.250 | 82 | 主组 |
| 此前两步自主 | 78.047 | 86.406 | 259 | −0.825 [−1.774, −0.076] |

真实反馈剩两条实际用到的规则，82 次命中，扫描 786 条记录，只有 16 条满足，75 次查到的比例是零。31 次保持原预测，51 次改变概率，4 个时点有种子发生分类变化。把全部新读数及其方向隐去，保留日程、请求身份、是否返回后严格回到强自动结果。这里没有向预测器提供标题或其他原文。用上个时点的读数替换为 77.151%。相对强自动多数票改对 0、改错 1，精确 p=1。相对同日同服务改对 3、改错 2，p=1。相对同选题译法改对 4、改错 2，p=0.688。校准期反复用于开发，区间只在本轮内校正。保留原来的较好结果。

```bash
bash run.sh test_setread.py
bash run.sh value_setorder.py fit
bash run.sh value_setread.py fit
bash run.sh value_setread.py cal
bash run.sh value_setread.py inference
```

逐题与申请记录在 `release_library/tests`。每项宏 F1、κ、平衡准确率和 AUROC 见 `trials/setquestions/cal/summary.csv`，三种子见同目录 `seed.csv`。逐项及七项配对检验见 `diagnosis/contrast/setquestions/mechanism/paired.csv`。本次没有打开训练尾段及原验证、测试标签。

### 从预测收益改为学习资料支持的方向

在已结算的两段历史中对齐同一个问题。纽约的区域预报、地面观测、公开文件中，早晚请求原始累计收益的相关分别为 −0.528、−0.621、−0.517。加上早期的采纳规则后依次为 −0.472、−0.569、−0.562。改用按测量先验排名并扣除原预测可解释部分后，与分类概率残差的关联方向，早晚分别相关 +0.597、+0.543、+0.245。只按以往收益排问题容易忽略这种差别。其他任务并不全部同向。逐服务描述在 `concepts/transfer.csv`。多个问题高度相关，不能视为独立样本。跨任务同段相关只供诊断，未交换待评估时点的真实类别。

1. 只在最早历史中按时间分两段，隔离边界。真实组看每条历史度量在两段中更支持哪一类，隐藏组只看度量名，错配组循环移动两段的方向，空白组保留档案说明和已有背景。每个条件 74 次，包括 56 次指定一类档案探查，18 次自行选档案。第一步只能写 2 至 8 词的主题，没有可执行条件。第二步另起上下文，仅给目标、选题与记录说明，至多写 4 个关键词或测量名，并区分支持与反对。完整的历史反馈不出现在第二步。
2. 每个账本都保留拒绝。296 次中有 154 次停止。142 次有选题，需 106 条不同的写词提示。真实、隐藏、错配、空白各有 22、23、24、24 条完整提案，都只覆盖三个天气任务。36 次期货题在写词时全停。训练探索只补前次拒绝的部分。154 个空选题重新给出候选，未完成的 203 处需 109 条不同的写词提示。实时策略仍可不搜及读后放弃，强行补提只在训练时发生。
3. 探索后各有 58、51、56、57 条可用。71 条长度超限，3 条在正反两侧重复同一词，均不执行。查询正文允许任意单个英文词。仅自动参照的词表由最早起步段中最多 256 个常用词组成。数值观测保留各字段统计的可用数和整组数据条数。额外查询引出的 6 个新词项按原任务的时钟增补，其余复用既有记录。前两次向量清单共新增 949 和 24 个向量，后者直接用了已有的另两个。
4. 对 72 个不同的档案、主题、所取字段组合，按题义与时段描述逐条编码。测到核心量 15，相关代理 16，时间、对象或聚合方式不匹配 12，仅能证明正文提及 29。例如全天成交量不能证明早盘放量，行业均值未测到行业间分化，利率一词不足以证明某家央行作出了决定。真实组的 58 次里，直接对应 6，代理 13，错配 14，提及 25。标记只供解释，是一次研究过程中的语义核对，没有独立人工标注，不参与筛选、训练或预测。词表、输入及读数的散列另存，避免更换问题后复用这些判断。

```bash
bash run.sh value_topiccheck.py
bash run.sh value_topiccredit.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_topiccredit.py write --physical=0
bash run.sh value_topiccredit.py count
CUDA_VISIBLE_DEVICES=2 bash run.sh value_topicterms.py write --physical=0
bash run.sh value_topicterms.py seal
bash run.sh value_topicbank.py build
CUDA_VISIBLE_DEVICES=2 bash run.sh value_topicbank.py encode --physical=0
bash run.sh value_topicbank.py match
bash run.sh value_topicbank.py acquire
bash run.sh value_topicoffer.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_topicoffer.py idea --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_topicoffer.py terms --physical=0
bash run.sh value_topicoffer.py seal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_topicmore.py embed --physical=0
bash run.sh value_topicmore.py merge
bash run.sh value_topicaudit.py
bash run.sh test_topiccredit.py
```

### 两类问题各自能增加多少信息

第一类让模型先选主题，再生成检索词并阅读具体片段。第二类则让它提出一个有方向的、可从档案测量的问题。每个问题含一个服务与至多四个词或字段。共得到 323 个不同的方向组合，真实反馈组用到 43 个。对字段均值或每篇正文中的词频，先用以往记录换算为分位，再扣除基线概率已经可以解释的部分。按模型给出的正反方向合成，用此前已结算的记录估计沿所提方向的非负修正，每类的对数变化最多为 ln(2)。

后段训练每 16 个时点前推一次，仅根据当时已结算的收益学习放弃或缩小调整。订购前估计实际采纳之后的收益，允许不订购。没有采纳的记录全部留在分母。分数均为重复开发的 1,067 条校准样本，七任务等权，三次训练取平均，绝非新验证。区间为同样本时间块重抽样 20,000 次，主块长 8，每组对比内部同时校正，未校正项目历次探索。改对和改错按多数票计数，精确检验关注正确率，与宏 F1 不同。

第二类单独叠在强自动基础上，宏 F1 为 77.473 ± 0.611，曲线下面积 86.258。额外请求 209 次，扫描 16,912 行，读取 571 个词项或字段共 20,960 个值，缺失 0。读后保持 72 次，更新 137 次，仅 13 个时点有至少一个种子改变分类。

| 第二类相对的对照 | 对照宏 F1 | 差值，百分点 | 19 项校正区间 | 改对 / 改错 |
|---|---:|---:|---:|---:|
| 强自动 | 77.242 | +0.231 | −0.209 至 +0.906 | 3 / 2 |
| 同日同服务同词数自动 | 77.222 | +0.252 | −0.460 至 +1.155 | 6 / 4 |
| 同主题同词数，自动选近邻词 | 77.086 | +0.387 | −0.087 至 +1.104 | 7 / 1 |
| 同词，以历史定方向 | 77.167 | +0.307 | 0 至 +0.880 | 4 / 0 |
| 隐藏历史方向 | 77.229 | +0.245 | −0.385 至 +1.176 | 4 / 3 |
| 错配历史方向 | 77.318 | +0.155 | −0.355 至 +0.973 | 4 / 3 |
| 无历史例子 | 77.633 | −0.160 | −0.604 至 +0.196 | 1 / 2 |

单看换词，维持按历史定方向，差值 +0.080，区间 −0.376 至 +0.534。扩展拒绝提案前后分类一致。不能据此认定反馈、生成词或额外探索各自有效。

将两类搜索作用在同一份强自动预测上。只有一方改动就沿用它的原预测。均有改动时，按类别计算相对原预测的中心化对数变化，同向取更大者，异向抵消，完全相同则只算一次。组合主方案宏 F1 为 78.140 ± 0.549，曲线下面积 86.413。分别为 77.672、78.745、78.004。总请求 444 + 259 + 209 = 912 次。两种搜索有 63 个时点重合。对第一类结果又有 109 处改变概率，9 处至少一个种子改变分类。

| 组合与对照 | 宏 F1 | 对照宏 F1 | 差值，百分点 | 9 项校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|---:|
| 主方案对固定常规背景 | 78.140 | 75.812 | +2.329 | +0.693 至 +4.250 | 25 / 15 | 0.154 |
| 主方案对强自动 | 78.140 | 77.242 | +0.898 | +0.128 至 +1.846 | 11 / 4 | 0.118 |
| 主方案对同请求自动 | 78.140 | 77.302 | +0.839 | +0.041 至 +1.675 | 12 / 5 | 0.143 |
| 主方案对独立决定请求的自动 | 78.140 | 77.418 | +0.723 | −0.012 至 +1.505 | 10 / 5 | 0.302 |
| 主方案对仅第一类 | 78.140 | 78.047 | +0.093 | −0.193 至 +0.430 | 1 / 2 | 1.000 |
| 主方案对第二类换自动 | 78.140 | 77.929 | +0.212 | −0.429 至 +0.943 | 6 / 5 | 1.000 |
| 双方截齐返回数量 | 78.005 | 77.339 | +0.666 | −0.118 至 +1.489 | 10 / 5 | 0.302 |

前三项在块长 4、8、16 下区间下界均为正。但主方案前两次搜索返回 136 篇正文及 2,131 条帖文，同请求自动返回 129 篇及 2,406 条。离线逐时点截齐后双方各 121 篇及 2,131 条，最后一步读取的值总数也相同，区间仍跨零。独立自动用了 963 次。末步去掉历史例子得 78.318，但总请求 980 次。没有依据把这项换成主方案。当前支持的是开发期组合表现，不能据此认定自主生成不可替代或训练反馈带来稳定收益。完整任务、种子和区间分别见 `trials/{topicdirection,topicunion}/cal` 和 `diagnosis/contrast/{topicdirection,topicunion}`。

```bash
bash run.sh value_topicprobe.py sheet
bash run.sh value_topicprobe.py prices
bash run.sh test_topicprobe.py
bash run.sh value_topicvalue.py cal --orders
bash run.sh value_topicvalue.py cal
bash run.sh value_topicvalue.py inference
bash run.sh test_topicunion.py
bash run.sh value_topicunion.py cal
bash run.sh value_topicunion.py contrast
bash run.sh value_topicunion.py diagnose
```

### 对应问题时间和对象的事实表

旧方向法第二步中标普有 92 个允许下单的时点，却没有一个获准追加。标普的行业活动和期货两条问题在前向历史产生了 +0.289 和 +0.467 的累计概率收益，但两条都平均每种子净多错 1/3 个分类。日经反复查利率一词，39 次购买中 38 次保留，1 次改变概率，0 次改类。流感阳性查机构缩写两次，都保留了原预测。于是先修订可查的事实，再做训练。

- 从已有的 [固定版本分钟档](https://huggingface.co/datasets/syncster-data/historical-market-data/tree/eff0dac55d843b3b83caec819efa213021a3e3e5) 恢复美国开盘前、开盘后和截止前各一小时。常规方案最后一段结束于收盘前 20 分钟，延迟方案再向前移一小时，提前收盘日按实际时钟。每段首尾五分钟各有成交记录并覆盖至少 30 分钟才出数。期货只用日内点数，基金用对数百分比。成交量相对过去二十个同窗口的中位数。680 个开市时点，ES 和 NQ 盘前合格 674 和 666 个，开盘后一小时 680 和 670 个。科技行业基金原档没有同等覆盖的盘前时段。11 个行业与标普基金齐备时才计算行业离散程度、涨幅领先比例和相对表现。开盘后 680 个，收盘前 679 个。价格和成交量不能回答机构的真实订单方向。价格来源存在事后整理的限制。
- 对应 [逐站点原文](https://mesonet.agron.iastate.edu/nws/text.php) 和 [预报矩阵格式](https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf)。按发布版本、站点、可用时间、预报起止和原始正文散列校验。最初只接受唯一的完整 12 小时段，结果恰好全部拒绝。逐一核查发现每个目标日都有两段。保留该诊断记录，另按前后半日分别恢复各自的 12 小时概率和总量区间，逐行还原先前全天均值、峰值。对温湿度和现象等级，每半日须四个三小时间隔的时刻齐全，缺失不记无雨。常规时间三地共 32,076 个站点窗口，两段与八个快照都齐全的 32,050 个。在按预测时点左连接后，纽约、旧金山、休斯敦分别有 15,495、12,444、3,111 条站点记录。其中前后两段概率不同的分别为 10,463、3,521、1,857 条。这些计数只说明测量能力，不能当作准确率提高。
- 执行顺序如下。计算耗时分别约 5、63、37 秒，基础表和核查程序都不使用标签。

```bash
bash run.sh test_clockfacts.py
bash run.sh value_clockfacts.py
bash run.sh value_periodfacts.py
bash run.sh value_halfperiods.py
```

### 组合方案在训练尾段只生成预测

1,071 个目标依次为 226、226、226、149、149、43、52 个。完整片段和删句判断分别需要 2,795、2,995 条不同的提示，耗时约 865、877 秒。相同提示和上下游模型复用缓存。已核对四套输出中所有组的输入顺序、预测哈希、三种子概率和决策一致性。依次有 102、35、25、43 组，包含同一基线的重复引用。主组合与同等请求对照均为 399 + 248 + 207 次。截齐返回数量后两组各用 114 篇和 2,059 条帖文，末步各读取 29,451 个值。这里不打开训练尾段答案，不使用原论文验证或测试。以下在训练及校准依赖完成后执行，已有有效产物不用重做。

```bash
bash run.sh value_directquote.py review
CUDA_VISIBLE_DEVICES=2 bash run.sh value_linebatch.py initial review read --physical=0
CUDA_VISIBLE_DEVICES=3 bash run.sh value_linebatch.py initial review delete --physical=1
bash run.sh value_facttrade.py initial review
bash run.sh value_tworeceipts.py initial review
bash run.sh value_topicvalue.py review
bash run.sh value_topicunion.py review
```

### 将测量反馈与写词分开

按当时钟可用性接入表格与新闻。每个气象任务可以查询 64 个预报量、44 个实况量，两项金融有 132 个行业量、24 个期货量。每个可训练任务用早期 256 个新闻词作机械检索参照，写词者可提出词表外的内容词。不同任务共用决策逻辑，档案仅规定哪些读数可以查询。新闻词只代表提及，不能当成事件确认。按最近站点和区域均值分别读取。预报缺失不找另一个站点填补。两个市场序列首条起步记录没有时钟，空记录的时间为 0，明确要求既无内容又无请求，任何可见条目的时间仍须严格早于截止。已完成的三地正常记录保留原校验。另做一小时延迟时，末段行情说明由提前 20 分钟变为 80 分钟，标识和其他描述必须一致。

用同一份 9B 早期无反馈草案，对每个有序类别对设置指定档案的探查及可自由选档案的提案。只在两段更早的历史中展示扣除已知背景后的方向关联，不给将来内容或结局。可用项先按方向一致性取至多 12 个，按档案原顺序展示。隐藏数字时保留筛选后的名称，所以不代表完全没有历史信息。另设档案内错配信号后再选、仅看说明两组。无历史的旧草案也交给同一写词者。第二次提示只能看到任务、资料说明、主题与可用字段。可给出两个各带方向的读数，或放弃。没有题目、没有支持、格式错误要分开记录。后续在同题同日同预算下比较替代词、替代方向、无主题、真实和错置反馈，并单报自主查询成本。

```bash
bash run.sh value_measurelines.py
bash run.sh value_measurelines.py --delay=3600
bash run.sh test_countertopic.py
bash run.sh value_countertopic.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_countertopic.py write --physical=0
bash run.sh value_countertopic.py seal
bash run.sh value_counterterms.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_counterterms.py write --physical=0
bash run.sh value_counterterms.py seal
```

### 读数必须可见，再试一次遗漏方向的修复

四种反馈各 74 次，另加旧题。原样真实组 57 条提案能执行。模型将 11 个期货题用下划线分词，另保留一份只替换分隔符的清单，不允许将已经写出字段标识的题目按这个办法修复。276 条不同的原始写词提示，补充 30 条不同提示。真实、隐藏、错配、仅说明、旧题各有 68、67、65、58、72 个可执行查询，隐藏题目但保留任务和同一服务有 52 个。343 条新向量补足了 1,208 条记录。正文词允许超出机械词表，常规和再延迟一小时分别补了 21、25 个任务词项。每个读数必须有观测且历史有变化，任一不满足就原样回退。若仅有 1 项可见，按一次请求和一次返回计，不让这项单独参与修正。

去重后合计 465 条问题，真实组 67 条。只在可训练任务上用已结算的拟合后段定价。原先的采纳率按概率最高的类别估计。对三类任务，如果询问另外两类，最高类的对数增量恒为零。历史回放时标普和日经分别有 509 和 474 个有效的时点与提案组合被排除。修订后取被询问两类中原概率较高者的方向，二分类结果必须逐条复现。另交叉调换订单和采纳规则。自动对照按两个早期时段方向稳定性排序，普通组取前两项，扩展组检验前四项的所有二元组合，训练时同样可选择不搜和采纳比例。

主规则在 1,067 条校准记录上追加搜索 256 次、交付 512 个读数，0 次缺失。旧金山 97 次、标普 82 次、日经 77 次。另四项不追加。53 次没有有效增量，91 次读后拒绝，112 次概率改变，只有 3 个时点至少一个种子改类。主方案 77.310 ± 0.849，三种子 77.127、78.236、76.567，AUROC 为 86.256。以下区间校正 17 项预设对比，仍为反复开发的校准段。

| 相对对照 | 对照宏 F1 | 差值 | 同时区间，百分点 | 多数票改对 / 改错 |
|---|---:|---:|---:|---:|
| 固定常规 | 75.812 | +1.499 | +0.020 至 +3.372 | 18 / 14 |
| 强自动，停止追加 | 77.242 | +0.068 | −0.125 至 +0.497 | 1 / 0 |
| 自动独立下单 | 76.500 | +0.811 | +0.004 至 +1.846 | 9 / 4 |
| 扩展自动独立下单 | 77.183 | +0.127 | −0.689 至 +1.081 | 6 / 5 |
| 同日、同服务、同类别对、同数量自动 | 75.038 | +2.272 | +0.588 至 +4.096 | 14 / 4 |
| 隐藏数字 | 77.191 | +0.119 | −0.223 至 +0.608 | 1 / 0 |
| 错配历史 | 77.229 | +0.081 | −0.265 至 +0.513 | 1 / 0 |
| 只给说明 | 77.194 | +0.116 | −0.181 至 +0.633 | 1 / 0 |
| 不给主题，仅用任务写词 | 77.310 | 0 | 0 至 0 | 0 / 0 |

实际读取量匹配时两边扫描同一服务规模、相同 512 个有效读数数量，未校正的精确 p 为 0.0309。同服务自动需要照单购买，独立选择的强自动可以不买，后者才是更难替代的对照。相对前者的差异中，日经自动干预使宏 F1 从 64.453 降至 52.768，主方案保持 64.453。这不是新增纠错。按历史决定修正方向，模型生成词相对同题向量近邻词反而为 −0.773，区间 −2.048 至 +0.529。只看同词下方向的区别为 +1.365，区间 −0.049 至 +2.814。不做下划线修复、强制有提案就检索、撤销三类方向修复都没有改变主方案宏 F1。旧规则只用 174 次。当前结论是能修复机制上的遗漏，但没有可靠的额外提点。

```bash
bash run.sh value_countersplit.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_countersplit.py write --physical=0
bash run.sh value_countersplit.py seal
CUDA_VISIBLE_DEVICES=2 bash run.sh value_counterread.py encode --physical=0
bash run.sh value_counterread.py link
bash run.sh value_counterread.py acquire
bash run.sh value_counterread.py acquire --delay=3600
bash run.sh value_counterboard.py sheet
bash run.sh value_counterboard.py fit
bash run.sh value_counterretain.py cal
bash run.sh test_countertest.py
bash run.sh value_countertest.py cal
bash run.sh value_countertest.py contrast
bash run.sh value_countertest.py explain
```

### 将真实收益交给写词者

[SEER](https://arxiv.org/abs/2610.04109) 已用预测误差更新检索和事件知识。[TimEvolve](https://arxiv.org/abs/2609.24862) 预先保存不同路径，结果成熟后更新信任、路径和干预强度。[FASE](https://arxiv.org/abs/2609.32689) 用已完成实例和在线策略积累经验。因此仅以“能反思、能停搜、能学习是否改判”为题，区分度不足。[ForecastGym](https://arxiv.org/abs/2611.23045) 也说明，回看历史搜索时要尤其注意后来新增的内容。这里研究的问题缩小为同一份历史经验交给选题者、写词者，分别如何改变实际取回的、能纠正常规预测的事实。不能单凭流程与别人不同就宣称新方法有效。

逐读数检验为何两个有方向的词可能互相抵消。每批最多 16 个相邻时点，较早约四成作为起步，之后 946 个时点产生训练反馈。只用当时已结算的历史估计各读数与原先概率无法解释的那部分结局的关系。每个方向都与不搜索比较，记录三种子平均的概率损失改善和分类净改对数。选题仍用前述早期提案。第二次让模型写一个有方向的搜索词或测量名，允许立即停止。写词反馈包括已结算的收益、样本量和分两段的方向。隐藏组保留同一提示中的候选名称，错配组在这批名称上循环移位。名称按早期收益和方向一致性筛选，隐藏并未切断所有训练信息。无提示组另列。整个阶段是通过历史经验修订提问，没有更新 9B 参数。

| 选题得到方向依据 | 写词得到方向和得失 | 可用 / 74 | 题目不可用 | 写词主动停止 | 格式或字段不合规 |
|---|---|---:|---:|---:|---:|
| 是 | 是 | 68 | 6 | 0 | 0 |
| 否 | 是 | 70 | 4 | 0 | 0 |
| 是 | 否 | 56 | 6 | 6 | 6 |
| 否 | 否 | 59 | 4 | 6 | 5 |

全组共 759 条写词请求，去重后 617 条，约 5 分半。写词后在更晚的拟合历史中逐批估计实际采纳后的收益。单项读数的方向与当时已结算的关系相反时不反向使用。后续对照包括逐项统计、兼顾稳定方向、对全部原有单项候选自由选择、限制同日同服务同类别对、允许该限制下继续不搜、严格对齐两边均交付的读数。每组保留完整样本。普通新闻的回应仍为每篇中该词的平均出现次数。词语命中不能证明事件发生。

```bash
bash run.sh value_singlelesson.py
bash run.sh value_singlewriter.py plan
CUDA_VISIBLE_DEVICES=2 bash run.sh value_singlewriter.py write --physical=0
bash run.sh value_singlewriter.py seal
bash run.sh test_singlefield.py
bash run.sh value_singlefield.py prepare
bash run.sh value_singlefield.py fit
bash run.sh value_singleorders.py cal
bash run.sh value_singletest.py cal
bash run.sh value_singlefactor.py
bash run.sh value_singletest.py details
```

### 显示给选题者和写词者的收益，是否真的提高准确度

本轮 1,067 个校准时点，七任务等权、三训练种子。表内的“隐藏”保留经验题目和示例名称，只移除所显示的方向与得失。各组独立选择是否搜索及是否采纳，因而下表估计的是整套策略的变化。

| 显示选题反馈 | 显示写词反馈 | 宏 F1，% |
|---|---|---:|
| 否 | 否 | 77.330 |
| 否 | 是 | 76.381 |
| 是 | 否 | 76.237 |
| 是 | 是 | 76.202 |

双反馈组为 76.202 ± 0.435，曲线下面积 86.203。按四格等权算两项主效应，选题反馈 −0.636 个百分点，写词反馈 −0.492，交互 +0.915。三项同时校正区间依次为 [−1.420, +0.104]、[−1.925, +0.804]、[−1.329, +3.006]。无写词示例的探索组 77.573。对照中，关闭选题反馈时单独加写词反馈的差值为 −0.949，18 项校正区间 [−2.065, −0.116]，改对 4、改错 14。

| 双反馈相对的基线 | 基线宏 F1，% | 差值，百分点 | 18 项校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|
| 固定常规背景 | 75.812 | +0.391 | −1.856 至 +2.637 | 28 / 33 | 0.609 |
| 原强自动，追加读数遮蔽时也回到此处 | 77.242 | −1.040 | −2.664 至 +0.383 | 14 / 22 | 0.243 |
| 每个类别对和服务先选早段最优 | 76.512 | −0.310 | −1.785 至 +1.185 | 14 / 16 | 0.856 |
| 全部原读数任选 | 75.891 | +0.311 | −2.430 至 +2.599 | 22 / 14 | 0.243 |
| 同日同服务同类别对最优，双方均返回 | 76.419 | −0.217 | −1.482 至 +0.701 | 7 / 6 | 1.000 |
| 同题用相近的词，按历史定方向 | 77.218 | −1.016 | −2.727 至 +0.329 | 14 / 19 | 0.487 |

生成词不变而由历史定方向时分类完全相同，因此同题同方向估计程序下的换词差也为 −1.016。这里“最优”均指过去。主组追加 311 次，缺失 0，读后拒绝 79 次，修改概率 232 次，57 个时点至少一个种子换类。强制查 1,025 次，缺失 2，宏 F1 76.026。关闭读后拒绝得 76.240。以上区间只校正本次各组比较。到此该目录已有 168 份校准汇总、10,789 个带重复对照的组，筛选偏差仍然存在。

诊断关心改变类别的地方。日经被选中的读数在更早的拟合段里实际使用了 84 次，只有 2 个时点任一种子改类。按半平方和计，分类未变部分的累计概率收益 0.748，改变部分 0.130，多数票净改对为零。纽约的两部分依次为 1.184 和 −0.160。标普在拟合期的两部分都为正，但校准期变为 0.732 和 −0.522。校准期标普 5 个平稳被改成跌，日经 3 个跌被改成平稳。只提高概率精度、只在少数样本有微小证据、第三类受到牵连均需要分开核对。完整输出在 `trials/unitreceipt/cal`、`diagnosis/contrast/unitreceipt/{factor,secondary}` 和 `release_library/measure/unit`。

### 检验改判依据是否来自一个短时段

对上一节的 57 个去重双反馈提案及所有自动提案，复用已逐批估计的拟合期接受概率。先分开有分类改变和没有分类改变的时点。若有一个种子在提问涉及的两类以外改类，整条读数退回原预测。对剩余改变，在全体拟合段上精确计算对宏 F1 的影响，依次撤销任一连续 8 个时点的改动，保留所有样本作为分母。原改动及最差撤销情形的宏 F1 收益都须为正，且改类时点的平均概率损失改善也为正。沿用原先的收益价格，先锁定是否查询和问题，再看答案。主块宽来自既有约定。该检查无法消除多重筛选或时间分布变化。

拟合期 57 个提案中仅 1 个在这些条件下可以查询。不同问题的数目按任务分别计数。拟合期标普和日经两项，改变分类的 131 和 29 个提案时点中，分别有 59 和 14 个涉及第三类。重复时点可能出现于不同提案。

七任务校准结果为 77.118 ± 0.785，曲线下面积 86.340。仅标普追加 92 次，读取 11,040 条，无缺失，10 次跨类回退，82 次修改概率，11 个时点改变至少一票。相对上一节双反馈 +0.916，20 项校正区间 [−0.496, +2.545]。只阻止涉及第三类的改变得 76.995，只按短时段稳定性等条件预约但取消交付时的类别限制得 76.772。相对固定常规 +1.307 [−0.131, +3.086]，17 对 17 错，精确 p 为 1。相对强自动 −0.124 [−0.495, +0.079]，2 对 5 错，精确 p 为 0.453，三个种子都下降。同日同服务同类别对自动得到相同分类和分数。缩小改动范围可以减少损害，本轮未识别到自主提问独有的正收益。详见 `release_library/measure/unit/boundary`、`trials/boundaryreceipt/cal`、`diagnosis/contrast/boundaryreceipt/main`。

```bash
bash run.sh test_boundaryreceipt.py
bash run.sh value_boundaryreceipt.py
bash run.sh test_boundarycost.py
bash run.sh value_boundarycost.py cal
bash run.sh value_boundarycost.py contrast
```

### 给外部资料补上可核查的后续结果

从一个失败入手。9B 在 57 个去重提案中只找到一项对改判有跨时段支持的读数，自动方法也能选到。下一步检验是否能利用另一类资料，即相似时点发出的公告后来得到了什么观测结果。外部后续结果是辅助变量，不能当作原任务答案。每份材料分开保存原文或原始行情的索引、可见时间、客观读数、后续事实和后续可知时间。程序只保存最早校准日期之前成熟的后续事实。真正发问时还要截到当时已经成熟的更早记录。

| 公开资料 | 可用实体数 | 当前时刻可取的记录 | 拟合期有后续值的记录 | 后续变量 |
|---|---:|---:|---:|---|
| 气象站 | 38 / 51 | 42,788 | 24,481 | 观测中有较强降雨、有任意雨、仅小雨等 |
| 行业与其他交易基金 | 23 | 14,842 | 8,352 | 同一基金到下一时段的变动方向和幅度 |
| 同口径流感周报 | 3 个系列 | 406 | 176 | 两周内下一次公布的数值变化 |

计数单位是资料库中的实体时点。同一时点可以有多个实体，同一公告可能被多个任务或时点使用。周报三种口径保留单独标识，稀疏口径不保证可学。站点有预报不代表有雨量观测能力，不能把从未报告过某现象的站当负例。使用晚一小时的到达压力测试时，三个库分别有 42,826、14,839 和 406 个实体时点可用。

- 复用 [逐时预报原文](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins) 的旧版次，补充 2012 年 10、11 月四份月档。原来 10 站的 21,830 份报文直接复用，在预登记的站点范围内新增 65,760 份可解析报文，保留原始位置和散列。22 时版和 16 时版均预留 90 分钟，分别只读目标日 01 至 23、01 至 17 时的预报。若发布时间与目标日不符，该时点保持原判断。
- [地面观测](https://mesonet.agron.iastate.edu/request/download.phtml?network=NY_ASOS)取整点前后十分钟内最近的原报，等距选较早一条。校订、重建、同分冲突和不完整记录剔除。以 [NWS 的编码](https://www.weather.gov/media/surface/WSOH8.pdf) 区分轻、中、大雨，近场天气不算站内降雨。拟合期有 769,236 个能配时的站点小时，27,295 个含雨码，其中 6,024 个达到中雨或更强。时窗内至少四分之三有观测，整天结束再等 40 分钟才计为已结算。实际网络延迟无法逐条证实。按全体拟合内可核查日期作描述，纽约 KNYC 中等及以上雨与目标标签的相关为 0.29，任意雨为 0.35。旧金山 KSFO 分别为 0.30、0.22。气象站报码和目标城市逐小时描述有差异。
- 行情使用前述对齐的分钟档。只有收盘前预留时间的价格可以进入当前资料。后续事实也用相同预留时间的价格，到下次交易时钟再等一小时。SPY 可作为对照读数，不充当后续结果。周报复用原发布版和实际可用时点，合并重复内容，不猜测修订值。所有原始数据只存本地。

```bash
bash run.sh value_stationorigin.py
bash run.sh test_stationletters.py
bash run.sh value_stationletters.py observations
bash run.sh value_stationletters.py letters
bash run.sh test_casebooks.py
bash run.sh value_casebooks.py
```

### 让选题和查找分别接受已结算的外部反馈

[类比集合预报](https://journals.ametsoc.org/view/journals/wefo/38/8/WAF-D-23-0018.1.xml)已经用相似预报对应的观测来估计分布。[历史类比研究](https://arxiv.org/abs/2607.13602)讨论智能体如何查找过往案例。[双上下文检索](https://arxiv.org/abs/2610.03491)也利用相似状态之后的序列。[SEER](https://arxiv.org/abs/2610.04109)则引入自进化的事件知识和检索。因此检索相似历史、读后来结果、反馈改查询都不能单独作为首次提出的贡献。这里独立干预的是智能体选择**核对哪种外部后果**和**用哪些事前条件找案例**。把外部核验收益与目标预测增量分开，检验两类收益是否能传递，以及是否需要语言模型。

1. 用同一 9B 给每对待区分类别提出三个角度，允许自由询问和停止。先写以后要核对的可观测现象，再写发行者与事前线索。与原任务对应的外部事件可能只是代理。用统一的本地 Qwen3-Embedding-0.6B 做语义检索，取最接近的后续指标、一家来源和三个输入指标，原文明确出现的来源代码优先。开放问题不限制措辞，可回答范围受当时档案约束。没有能力证实的金额或指数值不会作为已核实的事实输出。自动对照包括原题向量检索、只给选题、同来源同后续指标自动选择线索、所有来源和后续指标均可选。
2. 每 16 个档案时点更新一次，限定同一来源，后续结果必须在当前批次开始前已可见。同份公告至多一条，同一代理现象在过去必须观察到两种结果。对所有候选只用旧数据的分位变换。取三个指标的平均绝对距离最小的 16 条完整记录，等距选较近日期。用后续现象的出现比例做读数。统计组独立按早期关联强度和覆盖率选三个指标。单独比较近 16 条、同一批结果错位、只看当前指标分位。
3. 训练先核对相似历史能否比最近历史更好地预测同一来源的下一次外部事实。另在已结算历史估计其对原预测的增量，记录与保持原判、最近历史、仅当前条件的概率损失差及净改对数。旧判断能解释的成分先扣除，三种子的预测共享同一批证据。概率调整限制在每类对数变化不超过 ln(2)。没有先前可比记录即回退。外部资料的后续结果没有输入成当前事实。
4. 将初次措辞、真实检索映射、两类损益交回模型。选题者看后续指标的汇总，写词者看同一现象下各发布源的经验收益。二者都可以修改或停止。显示与隐藏分成四格，同样保留早次草案和返回的指标名称。再给出按后续指标或发行者错配反馈的负对照。这里的自进化是根据有时间约束的经验修订问题，没有更新 9B 权重。比较时用相同预测器、解析器、样本、提示预算、温度、种子和长度上限。重复提示使用同一份历史输出。
5. 初始 60 个请求，选题停止 1 个，写词停止 23 个，36 条有效。去重成 21 个任务内实际方案，只有 2 个同时达到外部得益、目标概率得益和分类净改对非负。首次连同对照共 515 个去重的档案查询。第二轮选题的 180 条回答通过本实验的自由文字检查，通用旧格式检查将其中含比较符的 1 条标为不合格。显示真实得失与隐藏相比，60 个提问中改写了 23 个，映射到不同后续指标的仅 4 个。与原题相比有 37 个改写和 9 个后续指标变化。

```bash
CUDA_VISIBLE_DEVICES=2 bash run.sh value_casequestions.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_casequestions.py phrase --physical=0
bash run.sh value_casequestions.py report
CUDA_VISIBLE_DEVICES=2 bash run.sh value_caseindex.py embed --physical=0
bash run.sh value_caseindex.py read
bash run.sh test_casehistory.py
bash run.sh value_casehistory.py
bash run.sh value_casereturn.py
bash run.sh test_caserevise.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_caserevise.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_caserevise.py goals --physical=0
bash run.sh value_caserevise.py check
CUDA_VISIBLE_DEVICES=2 bash run.sh value_caserevise.py phrase --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_caserevise.py terms --physical=0
bash run.sh value_caserevise.py links
bash run.sh value_caserevise.py recall
bash run.sh value_casehistory.py --delay=3600
bash run.sh value_caserevise.py recall --delay=3600
bash run.sh value_casegrade.py
```

### 通过外部结果核验的类比检索，能否超过强自动

更新后的 360 个写词位置共享 240 次不同提示的结果，238 个有效、2 个停止。真实双反馈组有 39 个不同的查询方案。撤去选题反馈改变 8 个短语，实际问题变化 9 个，撤去写词反馈改变 46 个短语、33 个实际问题。前者包含所核对的后果变化。这些位置中，只有 3 种方案同时满足早前外部核验有收益、对目标概率有增益和分类净纠正非负。

先锁定所有日期的意向，随后才取得当次材料。所有组使用同一强自动起点，其原有的 444 次请求未列为追加。下表为 1,067 条已重复使用的训练校准数据，三次训练等权，每次再对七任务等权。负对照任务不学习策略。主比较使用长度 8 的时间块配对抽样 20,000 次，另存长度 4 和 16 的结果。区间按组内多项比较校正，不能涵盖全部历史试验。实际成功返回 118 次，未返回 2 次，已返回但历史不足 0 次。共读取 1,888 个历史结果，34 次保持原预测，84 次改概率，只有 15 个时点至少一次训练改类。所有时点留在分母。

| 对照 | 追加次数 | 宏 F1 | 双反馈减对照，百分点 | 主组 18 项校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|---:|
| 双反馈 | 120 | 77.057 ± 0.659 | — | — | — | — |
| 固定常规背景 | 0 | 75.812 | +1.246 | −0.210 至 +3.027 | 16 / 16 | 1 |
| 强自动 | 0 | 77.242 | −0.185 | −0.674 至 +0.278 | 1 / 4 | 0.375 |
| 验证过的自动查询 | 369 | 76.895 | +0.163 | −1.275 至 +1.615 | 19 / 11 | 0.200 |
| 自动查询 | 369 | 76.940 | +0.118 | −1.506 至 +1.726 | 19 / 13 | 0.377 |
| 同日自动选择问题 | 120 | 77.095 | −0.038 | −0.730 至 +0.777 | 4 / 4 | 1 |
| 同日同对象同后果，自动选三个条件 | 120 | 77.326 | −0.269 | −0.901 至 +0.289 | 3 / 4 | 1 |
| 隐藏选题反馈 | 141 | 76.956 | +0.101 | −0.323 至 +0.554 | 5 / 1 | 0.219 |
| 隐藏写词反馈 | 123 | 76.887 | +0.171 | −0.450 至 +0.581 | 9 / 3 | 0.146 |
| 两者均隐藏 | 123 | 76.887 | +0.171 | −0.450 至 +0.581 | 9 / 3 | 0.146 |
| 近 16 条 | 120 | 77.135 | −0.078 | −0.592 至 +0.419 | 3 / 2 | 1 |
| 后果错位 | 120 | 77.275 | −0.218 | −0.784 至 +0.285 | 1 / 3 | 0.625 |

双反馈曲线下面积 86.310，强自动 86.229。遮蔽返回的读数后严格回退到强自动。双方只读共同返回的历史后，双反馈与同题自动的宏 F1 仍相差 −0.269。另做四格分解，按另一项反馈的开关各占一半。选题反馈贡献 +0.051（同时区间 −0.125 至 +0.227），写词反馈 +0.120（−0.296 至 +0.567），交互 +0.101（−0.251 至 +0.453）。这是向模型展示历史反馈的增量，不能当作自主生成相对自动写词的增量。

多数票变动逐条核对。纽约 24 次查问改错 2 条，休斯敦 56 次改对和改错各 1 条，标普 40 次改错 1 条。纽约的 23 次概率更新中 8 次改善、15 次变差。休斯敦虽然概率平方损失总和下降，分类净改对仍为 0。训练中后果可以被预测，不保证能弥补强基线的错误。初始未修改的提问为 76.634，去掉写词修改为 77.276，仅依据外部后果给请求定价为 77.305。没有证据把这条检索流程替换为主结果。完整输出在 `confirmations/experience/tests/cal`、`trials/caseverification/cal` 和 `diagnosis/contrast/caseverification`。

```bash
bash run.sh test_caseorders.py
bash run.sh value_caseorders.py cal
bash run.sh test_casetrial.py
bash run.sh value_casetrial.py cal
bash run.sh value_casefactor.py
bash run.sh value_casetrial.py details
```

### 同一请求量下，将材料、阅读和测量的差异拆开

只使用已保存的正文、片段读数和方向预测。以双方逐日等量的结果为端点，固定时点、服务、实际交付数以及末步扫描行数和读取值数。分别换首轮材料、次轮材料、首轮判读、次轮判读和最后的定向查询。平均这五项的 120 个替换顺序。换到最后一项时，依次比较自动选题选词、模型选题加自动近邻词、模型选题与用词加统计方向、模型给出方向。只有这一条内部路径可从现有预测还原，最后三个细项取决于路径。共计 64 种组合，四个可比端点必须还原此前结果，每项任务每种块长分解之和必须等于总差。这里探究已有差距的由来，不能用这些组合重新挑最高结果。

| 替换项 | 宏 F1 贡献，百分点 | 十项校正区间 |
|---|---:|---:|
| 第一轮收到的材料 | +0.180 | −0.197 至 +0.612 |
| 第二轮收到的片段 | +0.001 | −0.214 至 +0.242 |
| 第一轮读数及采纳规则 | +0.210 | −0.145 至 +0.612 |
| 第二轮读数及采纳规则 | +0.086 | −0.100 至 +0.313 |
| 末步选题 | −0.005 | −0.480 至 +0.478 |
| 末步写词 | −0.042 | −0.517 至 +0.419 |
| 末步指定方向 | +0.237 | +0.028 至 +0.542 |
| 前两轮材料合计 | +0.181 | −0.266 至 +0.660 |
| 前两轮判读合计 | +0.296 | −0.107 至 +0.735 |
| 末步合计 | +0.190 | −0.370 至 +0.770 |

合计 0.666 个百分点。三个小计与七项明细只有四舍五入误差。方向项的正差来自旧金山与休斯敦，其余五项均为零。固定两轮自主读者和其余动作，仅换两轮材料相对自动为 +0.020，改对 1、改错 0。固定两轮自动读者和其余动作则为 +0.312，改对 6、改错 3。两个比较的区间都跨零。不能把 0.666 全部写成找到更好材料的效果。

### 相同数量的材料是否来自相同的时段

核对原始编号和查询词，首轮有 42 个时点词不相同，只有 34 个时点材料变化。纽约、旧金山分别 1 个时点，标普 32 个时点。第二轮两组都交付 68 个片段，42 个片段不相同。标普这 32 天各交付 749 条带时间的公开讨论记录，741 条不同。它们是关于同一基金的网友发言，方向字段来自发言者已有的标注，不能当成新闻事实。原自动组直接取最近的记录，最早一条平均约在截止前 4 分钟。自主组 24 次选择舆论变化一类表达，最早一条平均在截止前 23.14 小时。另 8 次的 256 条里有 235 条包含 short，不能把这个词自动当作看跌信号。

1. 只替换双方原来收到不同帖文的地方。其余任务、日期和后续步骤保持原样。所有七任务的 1,067 条训练校准记录都留在分母。第一次重建交换时自动读者错用了材料提供方的请求编号，四格一致性校验在评分前停止。修复后从标普处续接，保留已有三项和全部匹配索引。由原始记录重建两种读者乘两类材料，逐个概率和分类必须还原原结果。
2. 用当天当时之前 24 小时内其他帖文，按时间最接近、不放回匹配。排除整组原始帖子。第二个对照再匹配是否标注方向，不匹配方向的实际值。没有缺额，平均绝对时差分别 11.22 秒和 20.57 秒。后者保留方向标注总数，前者多 54 条带标注的帖子。这些是查后机制诊断，真实部署前无法预知精确的匹配目标。
3. 另在最近 32 条合格邻居中无放回地抽取，固定随机种子作 255 次替代。这个分布只反映更换帖文，不代表样本抽样误差，也不是 255 次独立模型训练。每组用同一套已训练好的读者，不在替代材料上重新学习。

| 固定判读与后续步骤 | 自主词选帖 | 最近帖文 | 临近时间 | 临近时间及标注状态 |
|---|---:|---:|---:|---:|
| 自主 | 78.005 | 78.019 | 78.017 | 78.040 |
| 自动 | 77.719 | 77.339 | 77.484 | 77.285 |

固定自主判读，按时间及标注状态替换后，自主词差值 −0.035，六项比较校正区间 −0.270 至 +0.083，改对 0、改错 2、精确 p 为 0.5。固定自动判读为 +0.434，区间 −0.030 至 +1.071，改对 2、改错 1、精确 p 为 1。随机替代不差于原来的次数，在只匹配时间和另配标注两组中，自主读者分别为 148、142 次，自动读者分别为 77、41 次。暂不支持这些词选出的内容不可替代。完整数据分别在 `diagnosis/routeattribution`、`diagnosis/receipts`、`diagnosis/contrast/matchingclock/matched`。最后一步检索计数沿用原组合，仅看汇总表的 209 次会低估全程的 912 次。

```bash
bash run.sh test_routeattribution.py
bash run.sh value_routeattribution.py
bash run.sh value_changedreceipts.py
bash run.sh test_matchingclock.py
bash run.sh value_matchingclock.py orders
bash run.sh test_clockreader.py
bash run.sh value_clockreader.py cal
bash run.sh value_clockreader.py compare
```

### 从选公告到查具体一段，分开反馈并核验真实事件

[Do Your Own Research](https://arxiv.org/abs/2610.01955)、[AlphaBet](https://arxiv.org/abs/2610.22684) 和 [Forecast-Dojo](https://arxiv.org/abs/2609.28876) 已研究有时间边界的检索与预测训练。这里诊断模型改题和换词各自能否在相同发布记录中找到可以改进预测的片段。不能仅凭向模型传回分数主张新颖性。

- 复用同一正文索引和本地 Qwen3 向量。每份有至少两段不同正文的材料，去掉文内完全重复片段后以平均向量匹配选题。对选中的公告，再按第二个问题取最接近的一段，并取最接近文内平均向量的真实段落作参照。每次计两段，若重合仍照计并保持原预测。先验证其中每段都在该日期的可见列表中。第一段拟合、第二段拟合和校准段分别有 6,415、4,923、10,552 份可选文档，跨时段可能重复。文档级检索、摘要及其他各阶段的成本另计。
- 同一判读器只使用两段向量差的单位方向，从原概率不能解释的部分拟合有正则的多分类修正，岭惩罚为 1，采用类别中心化子空间上平均信息量的近似。按每个日期的不同非零方向等权分配，去除重复提案。每类对数变化至多 ln(2)。正文或典型段落单独学习作为对照。每批最多 16 个时点，仅用开始前已经结算的记录。拒收后精确保持原概率。
- 9B 有 60 个提问位置，先选题，后写文内定位词，允许在任一阶段停止。首轮 53 个题目、39 条有效查询。按是否用原预测问题替代主题及是否替代文内关键词构成四格。把前推的概率损失差和净纠正数按两种替换顺序各占一半分给两步。再把真实的旧材料对和各阶段反馈交给模型，可保留、改写或放弃。隐藏和反转反馈均保留相同示例与顺序，例子按差值筛选，因此隐藏组仍见到了有差异的例子。复用相同提示，第二轮有 144 个不同的选题提示、179 个不同的写词提示。显示两类、隐藏选题、隐藏写词、两者均隐藏、反转选题、反转写词，依次得到 33、33、28、24、33、29 条可执行查询。两次都没有得到日经的有效完整提案。初稿与改写使用相同模型及解码参数，没有更新 9B 权重。
- 在后续拟合段再训练不搜索和保留原预测。四格比较使用相同的无额外筛选规则。主组还要求同一公告内，比直接用原预测问题查正文有更好的概率收益，净改对不减少。先存所有请求，再查校准材料。匹配自动沿用相同日期和返回段数，原问题自动组也可用按历史误差统计的词。同一读者对照再锁住主组的采纳权重。查阅正文的字数并不完全一致。

| 1,067 条训练期校准样本 | 追加请求 | 宏 F1 | 主组减对照，百分点 | 组内校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|---:|
| 双反馈 | 29 | 77.268 ± 0.761 | — | — | — | — |
| 固定常规 | 0 | 75.812 | +1.456 | −0.059 至 +3.401 | 17 / 14 | 0.720 |
| 强自动 | 0 | 77.242 | +0.025 | 0 至 +0.122 | 0 / 0 | 1 |
| 独立确定请求的自动组 | 173 | 77.015 | +0.253 | −0.325 至 +1.146 | 4 / 1 | 0.375 |
| 同日自动 | 29 | 77.122 | +0.146 | −0.324 至 +0.620 | 2 / 1 | 1 |
| 同文档用原预测问题查找 | 29 | 77.268 | 0 | 0 至 0 | 0 / 0 | 1 |
| 最初草案 | 58 | 77.308 | −0.041 | −0.218 至 +0.082 | 1 / 1 | 1 |
| 强制查询可执行草案 | 877 | 77.191 | +0.077 | −0.093 至 +0.310 | 2 / 0 | 0.5 |

七项等权，训练种子分别得 76.924、78.140、76.739。只有最后一个种子比强自动多 0.076。主组曲线下面积 86.231，29 次请求均返回，4 次片段重合，另有 11 次未改概率，14 次改变概率，仅 1 处有种子改类。两项反馈的平均贡献分别为 +0.020（校正区间 0 至 +0.082）、0（0 至 0），交互 0。更换同篇查询有 21 处返回不同段落，宏 F1 仍相同。主组两段合计 7,527 字符，同篇原问题组 7,065 字符，同日自动组 6,667 字符。强制查询比同样 877 次的自动组高 0.605，区间 −0.228 至 +1.677，强制查询自身比强自动低 0.052。结果不能证明主动写词带来稳定收益。详细对比在 `diagnosis/contrast/publicationcontrol` 和 `passage_control/predictions/cal`。

事后核查本轮购买的一个具体问题，不向任何任务的决策器传回结果。休斯敦 27 次都想查世界时 18 点后新发的山洪警报。20 份危险天气展望、6 份区域讨论和 1 份分区预报，3 个所选片段含 flash flood，均不含完整的 flash flood warning。另从本地最初发布记录核对，当地所属县或分区、签发机构和时间都符合的有 2 条，按原始打印时段没有一条延续到预测开始。不能据此断言实际没有警报，或把临近材料当成已经证实的警报。阳性率有 2 次询问，均未更改概率。记录见 `passage_control/predictions/audit`。同一训练校准期已经用于多轮研发，没有独立性。

```bash
bash run.sh test_passagecredit.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairedask.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairedask.py phrase --physical=0
bash run.sh value_pairedask.py list
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairedask.py embed --physical=0
bash run.sh value_publicationindex.py early fit cal
bash run.sh value_passagecredit.py
bash run.sh test_passagerevise.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_passagerevise.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_passagerevise.py phrase --physical=0
bash run.sh value_passagerevise.py list
CUDA_VISIBLE_DEVICES=2 bash run.sh value_passagerevise.py embed --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_publicationplan.py embed --physical=0
bash run.sh value_publicationplan.py prepare
bash run.sh value_publicationlearn.py
bash run.sh test_publicationtrial.py
bash run.sh value_publicationorders.py cal
bash run.sh value_publicationtrial.py cal
bash run.sh value_publicationfactor.py
bash run.sh value_publicationtrial.py details
bash run.sh value_publicationaudit.py
```

### 对照两种容易混淆的外部事件

前一轮 39 个问题仅 3 个满足所有收益条件。稀疏类比可能让有效线索难以估计，搜索词看似不同也可能指向同一事实。本轮将两种问题分开验证。先检查外部预报能否预测其自身的后续事实，再追踪这些预报能否改善已有的目标预测。

- 复用已核实的站点逐时预报和观测、基金盘中数据、历史周报。共享一套多输出逻辑回归。用过去经验分位数、二次项、缺失标记和发布对象，正则为 8，同日总权重为 1。16 个时点更新一次，历史记录只纳入开始前已确认的结果，同一对象同一条记录去重。对象至少有 16 份有效历史且结果不恒定。外部后续观测不进入当前特征，最迟在训练校准开始前停止提供反馈。对照为同一对象的历史频率，以及只旋转已成熟记录的结果、保留各指标同时发生关系后再拟合。
- 独立核查名义日期与原截止时间。项目早期的逐时温度核查显示三地早段的最佳匹配比名义时钟早约一天。保留原预测、样本、目标日期、截止时间和标签。新问题只询问原截止后这段时间的外部状况，二者日期不同时只能作为前置线索。第一段拟合中，按名义日期一致才检索，纽约、旧金山、休斯敦分别有 99、103、91 条可用；按实际截止查询均有 348 条。第二段均为 234 条。晚到一小时的压力测试重取更早的一期，不向后找资料。
- 先核实服务自己的概率质量。下表是每个日期等权的外部事件概率均方误差，越小越好。训练段内按时间前推，跨日可能相关，多个测站也不能当作独立任务。周报按历史可用记录对应的查询日期统计。这里没有项目预测的宏 F1。

| 示例 | 日期数 | 记录数 | 历史频率 | 错配后重学 | 真实对应 |
|---|---:|---:|---:|---:|---:|
| 站点任意强度雨 | 643 | 20,938 | 0.1830 | 0.1849 | 0.0919 |
| 站点中到大雨 | 643 | 20,925 | 0.0867 | 0.0869 | 0.0548 |
| 基金绝对波动超过 1% | 350 | 7,652 | 0.2274 | 0.2179 | 0.1997 |
| 基金上涨 | 350 | 7,652 | 0.2490 | 0.2503 | 0.2507 |
| 周报数值上升 | 93 | 129 | 0.2406 | 0.2481 | 0.2469 |
| 周报低于前三期 | 93 | 129 | 0.2305 | 0.2415 | 0.2085 |

- 第二层用 9B 写自由文本，先提一个目标事件和一个容易混淆的替代事件，再生成检索一组相关报告的词。每个问题最多取三个报告对象。同一报告中两项都可用时才计入平均概率差。它只是检索到的信号，两项可以同时发生。语义匹配只能代表大致相关，自动映射会把“没有雨”匹配成“有雨但无中到大雨”。若双方映射为同一指标，停止该方案。首轮 60 个位置、57 对合法问题、56 次合法写词、46 个未重合的映射。生成器共用旧日志字段只识别普通短语，带竖线的成对回答要看本轮独立解析器输出。
- 用第一段已结算预测，从外部均方误差、目标概率损失和净纠正三方面反馈。选题见到每对事件跨所有对象的得分，写词见到对应事件对按每个对象分开的得分。分别有真实、隐藏和错配得分对照。所有版本均见最初请求和实际召回含义。没有更新 9B 参数。搜索基于时间受控的本地外部记录，不把链接到的代理指标写成原事件已发生。
- 预先确定下一段统一采用原强自动起点、同一修正器、无搜索与保留两个选择，比较双反馈、隐藏选题、隐藏写词、都隐藏、错配反馈、自动组、同日自动、同对象换问题和同问题换搜索词。固定常规组同样全量保留。拆开仅一个事件、仅一个来源、名义时钟、错配的外部观测和遮蔽回退。校准结果仅研发可用，原测试持续封存。

```bash
bash run.sh test_witnessmodel.py
bash run.sh value_witnessmodel.py
bash run.sh value_witnessskill.py
bash run.sh test_witnessread.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessask.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessask.py phrase --physical=0
bash run.sh value_witnessask.py list
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessask.py encode --physical=0
bash run.sh value_witnessask.py lookup
bash run.sh value_witnessread.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessrevise.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessrevise.py topic_vectors --physical=0
bash run.sh value_witnessrevise.py inspect
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessrevise.py phrase --physical=0
bash run.sh value_witnessrevise.py list
CUDA_VISIBLE_DEVICES=2 bash run.sh value_witnessrevise.py vectors --physical=0
bash run.sh value_witnessrevise.py search
```

### 成对事件的实际查询和目标预测

使用第一段拟合记录，在每个事件对上分别给出各对象的历史表现，重复命令共享读数。第二段前推估计决定是否发出请求、以及看完后应保留原预测多少。强自动可搜索每个可验证的单一事件与两两差值。报告对象可取目录最前的三个、按早期外部结果或目标收益或可用性选出的三个、或由问题和类别自动匹配的三个。另设不限制对象数量的对照。各组在新时点看到材料之前先冻结所有购买计划，申请后若没有读数则原样回退。新增时钟、晚到一小时、遮蔽读数、只读一个对象和只读其中一种事件的干预保留原购买计划。遮蔽指同一订单和返回状态下置零整个修正。

| 1,067 条训练校准数据 | 追加请求 | 宏 F1 | 完整反馈减对照，百分点 | 组内校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|---:|
| 完整反馈 | 77 | 77.512 ± 0.807 | — | — | — | — |
| 固定常规 | 0 | 75.812 | +1.700 | +0.012 至 +3.886 | 18 / 14 | 0.597 |
| 原强自动，亦为遮蔽结果 | 0 或 77 | 77.242 | +0.269 | −0.131 至 +1.088 | 1 / 0 | 1 |
| 自动选问题和对象 | 361 | 76.994 | +0.518 | −0.517 至 +1.590 | 12 / 5 | 0.144 |
| 同日自动 | 77 | 77.197 | +0.314 | −0.577 至 +1.262 | 3 / 1 | 0.625 |
| 同三个对象，自动选问题 | 77 | 77.290 | +0.222 | −0.256 至 +0.718 | 1 / 0 | 1 |
| 同事件对，自动选对象 | 77 | 77.605 | −0.093 | −0.642 至 +0.358 | 0 / 0 | 1 |
| 用选题文字代替搜索词 | 77 | 77.530 | −0.018 | −0.295 至 +0.199 | 1 / 0 | 1 |
| 只读正面事件 | 77 | 77.316 | +0.196 | −0.192 至 +0.718 | 1 / 0 | 1 |
| 初稿、两种单独隐藏、都隐藏 | 各 77 | 各 77.512 | 0 | 0 至 0 | 0 / 0 | 1 |

- 第二轮 180 次选题，按真实、隐藏、错配反馈分，分别有 43、44、45 对对应到不同的记录。262 个写词位置共用 169 个不同提示。真实双反馈组 42 个可用提案，按事件组合与对象集合共 23 种。隐藏选题反馈改变 25 个题目、10 个执行组合；隐藏写词反馈改变 21 个写词、7 个执行组合。变化没有带到实际使用的问题上。全部 77 次都在日经，50 次比较下跌超过 1% 和波动在 1% 以内，27 次比较下跌超过 1% 和下跌。对象都为 EWJ、DXJ、EWT。初稿和四格反馈的逐条概率完全相同，选题反馈与写词反馈的平均贡献均为零。新时钟恢复了训练覆盖但未增加这组订单的得分。
- 当次没有缺失，23 次保持，54 次调整概率，3 个时点有种子改类。三种子宏 F1 为 77.415、78.363、76.757，曲线下面积均值 86.242。强制查每个有可执行提案的时点共 1,025 次，宏 F1 为 76.985。完全采用每次可用修正为 77.327。以上使用原强自动作为起点，其共用的历史请求未算作追加。
- 相同的 77 次检索，双方实际拿到 221 份和 182 份报告、读取 72,414 与 66,145 条分钟记录。若只让返回份数、可用数和分钟数都一样的日期使用读数，只有两天保留，共 4 份报告和 1,468 条分钟记录；另外 75 天双方均维持起点，全部 1,067 条仍在分母。宏 F1 差 −0.018，校正区间 −0.187 至 +0.113，不能据此解释检索优劣。原始获取成本没有被抹去。
- 结果在 `trials/witnesspairs/cal`、`diagnosis/contrast/witnesspairs/factor` 与 `witness_probability`。截至本轮，共有 173 份校准汇总、10,957 个含重复对照的组别，组内校正没有覆盖历史探索。以上结果不支持将提点归因给反馈，也不支持优于同样问题的强自动选源。

```bash
bash run.sh test_witnesstrial.py
bash run.sh value_witnessledger.py
bash run.sh value_witnessorders.py cal
bash run.sh value_witnesstrial.py cal
bash run.sh value_witnessfactor.py
bash run.sh value_witnesstrial.py details
```

### 同步分钟后，比较相同问题和不同检索词

上一次等量比较把 75 个已查询时点变成了原样回退。改为事前按报表序号对应，重复对象优先对齐，其余按返回顺序配对。锁住原来 77 天的请求、每个问题、历史模型与保留规则。只比较发布时间、是否有完整记录及已训练的支持范围，在读数前取相同的分钟位置。共有分钟要达到原窗口一半，且前后五个位置都有记录，整组才能读。共同的指数背景与之前交易日统计保持不变。未改数据的 1,288 份记录重建了原来的特征和概率。未重新推理 9B、未改选题。该干预检验已有查询的机制，不能当作一次新验证。可用性与历史模型为共享索引成本。

- 单独匹配同日自动组时，双方各收到 178 份，61,794 条分钟记录。原先的 +0.314 个百分点不变。让五组同时读相同的时段，均可保留全部 77 天，每组实际 154 份、54,627 条。其余六项未发起问题，保留原预测。以下平均仍针对全部七项。

| 五组同步的训练校准比较 | 宏 F1 | 自主减对照，百分点 | 组内校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|
| 自主组 | 77.501 ± 0.755 | — | — | — | — |
| 同日自动 | 77.177 | +0.323 | −0.521 至 +1.259 | 3 / 1 | 0.625 |
| 保留问题，自动选择报告对象 | 77.625 | −0.125 | −0.585 至 +0.118 | 0 / 1 | 1 |
| 用题目本身作搜索词 | 77.530 | −0.029 | −0.354 至 +0.191 | 1 / 0 | 1 |
| 同样的报告对象，自动选事件 | 77.359 | +0.142 | −0.215 至 +0.530 | 1 / 0 | 1 |

自主组保持 22 次，更改概率 55 次，3 个时点有分类变化。数值按未四舍五入的值计算。相对强自动起点 +0.258，校正区间 −0.135 至 +1.047。这一步消除了当日实际读数数量不同的解释，但仍无证据说明搜索词更好。保存了每个时点的分钟掩码和对象编号，见 `witness_probability/synchronized`、`diagnosis/contrast/witnessminutes/dose`。

```bash
bash run.sh value_witnesssync.py
bash run.sh test_witnesssync.py
bash run.sh value_witnessbalance.py cal
bash run.sh value_witnessbalance.py compare
```

### 把一个问题交给两个不同的报告对象

[ForecastGym](https://arxiv.org/abs/2611.23045)讨论了重放冻结检索记录、分开比较检索与推理的必要性。[WorldReasoner](https://arxiv.org/abs/2606.11816)关注证据是否有效和正确预测的依据。这里改查同一个外部事件在两个对象上有何不同。历史预报器和资料库沿用上一轮。需要验证的是模型写的搜索词能否找到更好的参照对象，不能把两个地区或资产的差异解释成因果效应。

1. 在索引环节同步各对象的记录时间。按已发布的时间戳和字段是否完整取分钟交集。若不满足原读取条件，按有效分钟数从少到多剔除对象，平分时按目录顺序，直到满足或不足两项。只投影发生变化的输入，复用之前每个时间段的预报系数和历史排序，不重训。两个问题只要在同一日购买，同一服务内拿到的两份报告就使用相同分钟。原始时钟表中第一阶段与第二阶段合并在 fit 内，索引的 early 一行恒为零。实际实验分段由原有的顺序样本编号决定。
2. 9B 根据原任务定义提一个想核实的事件，用两组自由搜索词分别查找目标和参照，允许停止。既可指名对象也可写自然表述。事件原文完全相同则优先对应，否则使用语义最近的代理。对象按提到的代码优先、语义距离其次，要求两个结果不同，明确指名同一个对象则放弃。按最优可用项顺序返回，若前项缺失可能返回邻近对象。首轮 60 个位置，7 次停止，53 次成对搜索，24 次两边各含一个可用代码，8 个事件与目录描述直接相同。
3. 保持已知预测相同，用过去经验分位数把两份读数转成可比较的量，分别扣除原预测可解释的部分。再用较早记录拟合由参照读数解释目标读数的系数，岭惩罚为 8。用目标读数剩余部分更新预测，每类对数改变量至多 ln(2)。只有一份的对照严格还原旧单项读取器。对比只看参照、两项平均、直接相减、错配的预报与历史频率。
4. 第一段拟合期共 11,154 个事件与有序对象组合，加入不同检索顺序后为 11,261 个问题。每项按时间前推，训练结果须在每批开始前已可见。同一事件在不同对象上的对比相较于不查询、仅看目标资料的概率损失减少量，以及净纠正数和原指定对象的返回率，组成反馈。选题看各事件，写词看每个对象分别担任两种角色时的得分。完全隐藏或错配反馈仍见实际题目和原匹配。更新提示不等于修改模型权重。
5. 用后段独立估计是否购买和是否采用，冻结后比较自动全体有序对象、同样日程与同样事件的自动组、移除关键词、保持对象与替换参照、隐藏及错配反馈、强制查与强制用。所有自动组可保留原预测。另检验该步骤是否能在先前冻结的联合检索后增加价值，分别报告新增分量和总量。没有新的独立验证样本。

```bash
bash run.sh test_gaugeread.py
bash run.sh value_gaugetape.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_gaugeask.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_gaugeask.py phrase --physical=0
bash run.sh value_gaugeask.py list
CUDA_VISIBLE_DEVICES=2 bash run.sh value_gaugeask.py encode --physical=0
bash run.sh value_gaugeask.py route
bash run.sh value_gaugescore.py
CUDA_VISIBLE_DEVICES=2 bash run.sh value_gaugeupdate.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_gaugeupdate.py topic_vectors --physical=0
bash run.sh value_gaugeupdate.py inspect
CUDA_VISIBLE_DEVICES=2 bash run.sh value_gaugeupdate.py phrase --physical=0
bash run.sh value_gaugeupdate.py list
CUDA_VISIBLE_DEVICES=2 bash run.sh value_gaugeupdate.py vectors --physical=0
bash run.sh value_gaugeupdate.py search
```

### 成对对象的结果与更强起点

回放结束后，第二轮 180 个选题位置共 168 个不同提示，360 次写词共 204 个不同提示。完整反馈有 60 组可执行提案，其中 30 组各自明确记录两个不同对象的代码。按事件和首先匹配的对象去重得到 23 组。隐藏选题反馈改变 14 个题目文字、4 个优先匹配组合；隐藏写词反馈改变 35 个搜索词对、18 个优先匹配组合。只计算训练期校准的实际决策。负对照沿用原预测。

| 1,067 个日期目标，按七项等权 | 追加次数 | 宏 F1 % | 完整减对照，百分点 | 组内校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|---:|
| 完整反馈 | 148 | 77.381 ± 0.706 | — | — | — | — |
| 固定常规 | 0 | 75.812 | +1.569 | −0.216 至 +3.770 | 18 / 16 | 0.864 |
| 强自动起点 | 0 | 77.242 | +0.138 | −0.299 至 +0.585 | 1 / 2 | 1 |
| 自动遍历所有候选后选题 | 367 | 76.677 | +0.703 | −0.319 至 +1.786 | 21 / 7 | 0.013 |
| 历史表现选同数量候选 | 172 | 77.139 | +0.242 | −0.517 至 +1.057 | 3 / 3 | 1 |
| 同日自动 | 148 | 77.082 | +0.298 | −0.538 至 +1.156 | 11 / 4 | 0.118 |
| 同事件自动选对象 | 148 | 76.874 | +0.507 | −0.251 至 +1.307 | 13 / 4 | 0.049 |
| 同事件同首选对象，自动选参照 | 148 | 76.999 | +0.381 | −0.251 至 +1.047 | 7 / 3 | 0.344 |
| 保留购买和报告，只读目标对象 | 148 | 77.407 | −0.027 | −0.680 至 +0.592 | 5 / 5 | 1 |
| 初稿 | 153 | 77.069 | +0.311 | −0.031 至 +0.711 | 4 / 0 | 0.125 |
| 隐藏选题反馈 | 127 | 77.296 | +0.085 | −0.080 至 +0.354 | 1 / 0 | 1 |
| 隐藏写词反馈 | 180 | 77.205 | +0.176 | −0.243 至 +0.661 | 2 / 0 | 0.5 |
| 都隐藏 | 178 | 77.205 | +0.176 | −0.243 至 +0.661 | 2 / 0 | 0.5 |

- 四格两种次序平均，选题反馈 +0.042 个百分点，校正区间 −0.027 至 +0.145；写词反馈 +0.133，区间 −0.175 至 +0.487；交互项 +0.085，区间 −0.053 至 +0.289。相对初稿的变化还包含再次起草本身。其余控制见 `diagnosis/contrast/gaugecomparison`。表内多重比较调整仅用于区间，精确 p 为票决改对改错原始检验。
- 纽约、标普、日经分别购买 45、28、75 次，其他项没有购买。完整、同日自动、同事件自动等组均有一次缺失，实际各 294 份报告，同一口径 51,538 个底层记录单位。自主组两侧都按首选返回 127 次，另 20 次首选参照缺失或冲突，改用备选。返回后保留 49 次、改概率 98 次、至少一个种子改类 15 次。只收首选结果得 77.333，强制搜索得 77.167，始终采用得 77.129。相对强自动，日经宏 F1 上升约 1.46，纽约和标普均下降。宏 F1 与多数表决的错误计数不一定同向。
- 沿用上轮冻结的合并方式。联合前后 78.140 → 78.143 ± 0.660，新增 +0.003，调整后 −0.476 至 +0.485，改对 2、改错 3。三种子为 77.688、78.900、77.843。只读目标对象 78.220。完整 1,060 次请求比相同次数的自动流程高 1.289，校正后 +0.116 至 +2.390，但早期收到的报告和帖子数不同。相对固定常规 +2.332，区间 +0.411 至 +4.592；相对原强自动 +0.901，区间 −0.001 至 +2.016；相对允许自动组只用较早几轮的结果 +0.725，区间 −0.227 至 +1.697。
- 再把早期读数也限制为 121 份文档、2,131 条帖子与 20,960 个读数，自主 78.008 ± 0.601、自动 76.890 ± 0.509，差 +1.118，校正区间 −0.004 至 +2.227，改对 20、改错 6，精确 p 为 0.0094。新步骤相对同一早期流程依然只有 +0.003。不能将原流程的效果或强迫自动组增加查询后的劣势算成新步骤的贡献。完整记录见 `paired_sources/integration`、`diagnosis/contrast/gaugeintegration`。

```bash
bash run.sh test_gaugetrial.py
bash run.sh value_gaugefit.py library
bash run.sh value_gaugefit.py proposals
bash run.sh value_gaugeorders.py cal
bash run.sh value_gaugetrial.py cal
bash run.sh value_gaugeunion.py cal
bash run.sh value_gaugefactor.py
bash run.sh value_gaugeunion.py compare
bash run.sh value_gaugetrial.py details
```

### 逐站追查到底有没有原文

独立扫描已冻结的 2012 年 10 月至 2015 年 11 月[气象公告月档](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins)。每天 16 时与 22 时两版，共 76 个压缩文件。逐站统计文本头、进入旧解析器的公告、进入可用时间的预报及另一个观测服务的历史原报，保留每份正文的来源与字节偏移。以下数字来自本地档案检查。

- 纽约 18 个站均有预报。旧金山 13 个中有 11 个。休斯敦 20 个中原有 9 个，恢复 4 个。KDKR、KGYB、KLHB、KPKV 各有 2,305 份符合新格式的原文。以前缺连续的气温、露点、风向、风速、阵风五行会舍弃整份。现在只对确切缺这一组、其余必须字段齐全的记录复用原 25 小时时序核查，缺行始终为空值。同一时刻矛盾的版本一律剔除。实际恢复 9,220 份且没有冲突。
- 可与项目时钟对应的新增 22 时预报 4,504 份，其中 2,628 份可在校准之前配到后续观测。早一版的延迟对照是独立的 4,508 份与 2,638 份，不能与常规版一起计作互相独立的样本。仅对新增四站沿用原时间顺序流程，原 38 个站点的结果逐个验证不变。新增站点 2,503 条可评的任意强度降雨预报，日期等权概率均方误差为 0.0962，历史频率 0.1649，错配后重学 0.1692。它们的外部预测价值与能否提升城市级目标是两个问题。
- 另有 9 站在这 76 个文件中没有相应的原始公告头，均可找到部分历史实况，不把实况改名为预测。早前的计划、分数和预算不改写。见 `paired_sources/coverage`。

```bash
bash run.sh test_gaugeedition.py
bash run.sh value_gaugestations.py
bash run.sh value_gaugeedition.py
bash run.sh value_gaugepatch.py
```

### 只订一份报告及补库前后对照

原有问题还可以只订目标对象。单份返回不要求同时找到参照。对训练输入逐项核对，只改此前确实不同的 16 条阳性率候选和补库影响的 22 条休斯敦候选。其余复用。检索前冻结提案与购买日程，再累计新读数。对照固定日期自动选题、固定事件自动选对象、固定对象自动选事件、自动独立决策、强制搜与强制用等，见 `paired_sources/solo`。沿用原来双份订购日程的 148 次，单份版概率和分类在七项中全部还原原有只读目标组。只要首个可用对象存在便可读，另测仅接受第一顺位的条件。

| 训练期校准 1,067 个目标 | 请求 | 宏 F1 % | 新单份方案减对照，百分点 | 23 项校正区间 | 改对 / 改错 |
|---|---:|---:|---:|---:|---:|
| 按单份历史收益决定 | 122 | 77.034 ± 0.545 | — | — | — |
| 固定常规背景 | 0 | 75.812 | +1.222 | −0.609 至 +3.411 | 20 / 20 |
| 强自动起点 | 0 | 77.242 | −0.209 | −1.353 至 +0.646 | 3 / 6 |
| 独立决定的单份自动 | 323 | 76.665 | +0.368 | −0.593 至 +1.301 | 11 / 7 |
| 同日自动 | 122 | 77.196 | −0.162 | −0.947 至 +0.578 | 2 / 6 |
| 同事件自动选对象 | 122 | 77.098 | −0.064 | −0.826 至 +0.630 | 2 / 5 |
| 同对象自动选事件 | 122 | 77.278 | −0.245 | −0.643 至 +0.133 | 1 / 5 |
| 9B 初稿 | 121 | 77.302 | −0.269 | −1.328 至 +0.162 | 0 / 1 |
| 隐藏选题、隐藏写词、都隐藏，各自 | 122 | 77.034 | 0 | 0 至 0 | 0 / 0 |

- 122 次只在纽约 45 次、日经 77 次。四个同日组均返回 121 份，共 19,304 记录单位。自主组一次缺失，19 次收到后保留，102 次调整，26 次有种子改类。隐藏选题、写词、两者后，分别有 77、31、77 个日期的程序编号不同，都没有变更实际对象。37、16、53 处概率有差异，分类全部相同，四格主效应和交互在宏 F1 上均为零。保留此前 148 次订购日期并只读第一方得到 77.407，换同事件的自动选对象有 77.677。
- 训练账本按原条件要求活跃数至少 12、概率损失收益为正且平均净改对非负，另按当时基线概率加权复查。休斯敦 56 个具备改类可能的时点，自主提案去重后仅 4 条，首选为 KIAH 或 KMCJ，后者 234 次均无原预报。4 条按实际交付计算的训练净改对都为负。补库使自动全表合格项从 10 增至 17，带来 55 次返回对象变化，宏 F1 变化 −0.101，校正区间 −0.430 至 +0.230。自主没有改动。固定旧订单时两组分类不变。旧金山 3 个、标普 10 个自主候选也都未通过原规则。不能通过放宽保留条件或把附近站点称作首选来解释这一失败。
- 加在先前的组合上，78.140 → 77.954 ± 0.517，新增 −0.186，校正区间 −1.332 至 +0.558，改对 2、改错 3。相对可跳过本步骤的独立自动为 +0.536，区间 −0.605 至 +1.600。两边都用 1,034 次，截齐早期 121 份文档和 2,131 条帖子后为 77.842 对 77.105，+0.737，区间 −0.282 至 +1.808，改对 10、改错 4。不会替换既有组合。结果见 `diagnosis/contrast/{soloreport,solointegration}`。截至此步，本轮输出目录 178 个有校准汇总的目录，11,122 个方法行组，含重复对照。所有区间仅在各自的预设组内调整，不能抵消反复开发。

```bash
bash run.sh test_soloreport.py
bash run.sh value_soloarchive.py
bash run.sh value_soloorders.py cal
bash run.sh value_solotrial.py cal
bash run.sh value_solofactor.py
bash run.sh value_solounion.py cal
bash run.sh value_solounion.py compare
bash run.sh value_solotrial.py details
```

### 资料发布者与事后核验对象可以不同

前一轮休斯敦常问 KMCJ。该站在索引里看起来离目标近，实际上没有逐时预报告示。回查既有 [IEM 原报](https://mesonet.agron.iastate.edu/request/download.phtml)，日切点前 30 至 90 分钟内取最后一份合格原报。该站有 1,072 日可取，气温与露点差均有数据。但在这些日期中，671 个可核实的历史时段六类降水或雷暴事件全为零。这说明没有正负变化可供该站本身的判别学习，不能断言天气一直晴朗。同样检查 51 站，收到 54,779 份，较早可结算 31,310 份。原预报缺失的 9 站中，只有 3 站能从自身这份报告学出有正负例的后续事件概率。额外延迟一小时得到 54,854 份与 31,321 份，单列。实况保留行号和时间戳，预报保留版次，另起索引。

将查到的资料与将来用来判断真假的记录拆开。例如可以问 KIAH 次日会不会报告雨，查 KMCJ 当前露点差等信息。也可以问一种基金的后续波动，查另一个基金的即时报价，或者问一个统计指标的后续周报，查另一个指标上次公布的变化。档案适配器负责时间与单位。所有任务共用同一种学习过程，不把未报道的情况补成事实。按历史发布编号去重，周报只在新发布时提供新信息。本次核验放开要求事前必须有该站预报的条件，31,500 条历史站点时段、8,352 条基金历史记录、176 条周报记录进入核查，均在校准开始前已经结算。两个金融任务共享同一个档案与一次计算。城市任务仍使用原来匹配的地区。没有查看校准后发生的外部结果。

每次前推 16 个时点。每种来源只取自己的已公布信息，按过去数据变为分位数。核验事件在过去有至少 16 个配对点且正负都出现，才拟合带岭惩罚 8 的一次逻辑回归更新。使用该组合本身的历史频率和把过去结果按时间循环移动一半后的重学预测作对照。每个日期在相同一张表内权重相同，下表只统计查询对象与核验对象不同的外部事件。数值为概率均方误差，越小越好。没有城市标签、指数分类或医疗任务准确率的含义。

| 来源与要核实的事件 | 不同日期 | 所查报告 | 历史频率 | 错配后重学 |
|---|---:|---:|---:|---:|
| 纽约，预报，任意强度雨 | 643 | 0.1297 | 0.2237 | 0.2323 |
| 纽约，实况，任意强度雨 | 644 | 0.1879 | 0.2245 | 0.2347 |
| 旧金山，预报，任意强度雨 | 643 | 0.0624 | 0.1194 | 0.1377 |
| 旧金山，实况，任意强度雨 | 643 | 0.0865 | 0.1193 | 0.1380 |
| 休斯敦，预报，任意强度雨 | 643 | 0.1275 | 0.1896 | 0.1971 |
| 休斯敦，实况，任意强度雨 | 644 | 0.1670 | 0.1894 | 0.1948 |
| 基金，跌幅超过 1% | 350 | 0.1562 | 0.1546 | 0.1589 |
| 基金，变幅在 ±1% 内 | 350 | 0.2127 | 0.2269 | 0.2340 |
| 周报，比例升高 | 34 | 0.2503 | 0.2411 | 0.2368 |
| 周报，比例下降 | 34 | 0.2462 | 0.2697 | 0.2516 |

KMCJ 实况用于估计 KIAH 有雨，643 个历史日期为 0.18090，对应频率法 0.21737。以 KMCJ 自身作对象则一条也不成立。完整记录见 `paired_sources/indicated` 和 `paired_sources/cross_report`。同一发布可支持多条分析，表格行数不可相加作独立样本量。

[自动出题并核验](https://arxiv.org/abs/2601.22444)、[可回放的预测环境](https://arxiv.org/abs/2609.28876)以及[时序概念瓶颈](https://arxiv.org/abs/2410.06070)已有相关研究。接下来要检验的具体差别是让两个决策收到不同反馈。选题要看旧事件能否解释原预测的错误，查找要看过去该资料能否预示同一事件。保持原预测、自动检索、隐藏和错配这两份反馈分别检验。尚无依据声称首次提出或有稳定提升。

```bash
bash run.sh test_crossforecast.py
bash run.sh value_directreport.py
bash run.sh value_recordpanel.py
bash run.sh value_crossforecast.py
```

### 自主核实一个事件，如何分开检验选题与检索

1. 选择能解释旧预测失误的核验对象和事件。最早可用的训练期上，先扣除已知基础概率能解释的事件变化，再与两类预测的残差之差算相关。发给 9B 的反馈按真实、隐藏、在有数据的项间轮换三种处理。对每一个核验目标，写词者只能看到各资料以往对该外部事件的概率均方误差相对历史频率的变化，以及覆盖数。写词者看不到目标类别的历史对错。这里是把训练经历用于修改查询及学习执行规则，没有更新 9B 权重。
2. 第一遍产生 180 条不同的自由选题，真实反馈下 60 个有 59 个问题。未明确写出对象的 6 个都在问美联储公告，其中 4 次询问会议纪要。不能把它们自动映射成基金波动。先保留旧搜索，再把检索工具实际能支持的事件交回模型，请它确认、改问或放弃。新选题回执只接受真实列出的核验对象和事件。真实组接受 50 次，其中 33 次与初次解释的对象或事件不同，6 次仍选不可用项，4 次拒绝。美联储的 6 次都改成了基金类问题。隐藏组接受 16 次。初稿隐藏组另有 24 次以整句表示放弃，按原格式计解析失败。
3. 自由写词只在已确认的事件上进行。三类反馈之外，另给 9B 和统计选题者同一个自动对照。按较早历史的相关绝对值乘样本量平方根给核验目标排序，同一对类别两种方向各取三个候选。自动查找按早期对该事件的概率收益选择报告。9B 为这些目标及它自己的目标写词，261 个不同提示只新增 192 个。搜索以指名的精确代码优先，剩余用本地相同向量模型按语义排序，最多三条满足历史条件的匹配。另去掉显式代码、只用题目原文、只按首个命中执行。返回条目数不足时保留缺口。
4. 首次请模型确认候选字母，213 条不同提示全部回复停止，保留零结果。为每项加上实际字段和类型，再让模型按报告代码确认。229 个位置对应 127 条不同提示，156 次拒绝，39 次只报代码，34 次复制整行或以完整字段结束的唯一前缀，严格匹配方可恢复。完整组 60 个位置中 28 个有词和候选，20 次拒绝，4 次只报代码，4 次复制，最终有 6 种不同组合。拒绝不会被自动替换。只收单个代码时宏 F1 为 77.242%。检索消融涉及生成用词、选中实体和停搜，不能单独当作自然语言措辞的效果。
5. 过去事件能解释哪类原预测残差，用当时已成熟的事件标签拟合。读到新资料之后只用相对旧频率的外部事件估计，去掉基础预测可解释部分。以前的外部预报和核验结果去除该部分后，以最小二乘估计可采信程度，限制在 0 至 1。对数变化限制在 ln(2) 内。随后另用每批之前的记录学习按方向保留或采用、是否值得查询。与直接用各报告的历史风险拟合目标修正作对照。从无到有的虚拟事件、当期真实事件结果和未来标签均不交给模型。共有 12,403 种有训练历史支持的组合，自动策略可用全部。两个预测目标共用市场资料，但目标收益分开计算。
6. 冻结查询日程，再生成校准预测。保留无记录、未使用、没有资格或没有提案的所有时点。除了独立方案，逐日期配对请求、收到的报告数和底层记录数。再分别保持服务类型、报告来源、核验目标不变。两组四格分别衡量历史反馈和决策方式，六个主效应或交互项作组内校正。第一轮程序需要在发出选择提示前生成签名回执，顺序已列入下面的复现命令。只读取缓存，不重复付费推理。

| 训练期校准，七项等权 | 新请求 | 宏 F1 % | 全自主减对照，百分点 | 23 项校正区间 |
|---|---:|---:|---:|---:|
| 9B 选题、查找、确认 | 56 | 77.192 ± 0.823 | — | — |
| 固定常规 | 0 | 75.812 | +1.380 | −0.122 至 +3.363 |
| 强自动基础或遮蔽新内容 | 0 或 56 | 77.242 | −0.050 | −0.185 至 0.000 |
| 自动查所有候选择一 | 369 | 77.498 | −0.307 | −1.215 至 +0.728 |
| 同一天同样交付自动检索 | 56 | 77.217 | −0.025 | −0.176 至 +0.109 |
| 统计选题、统计查找 | 249 | 77.259 | −0.067 | −0.410 至 +0.375 |
| 9B 选题、统计查找 | 194 | 77.126 | +0.066 | −0.240 至 +0.420 |
| 统计选题、9B 查找 | 103 | 77.236 | −0.045 | −0.556 至 +0.500 |

- 两种顺序取平均，相对统计方案，9B 选题 −0.089 个百分点，校正区间 −0.413 至 +0.258。生成搜索词并选择结果 +0.022，区间 −0.298 至 +0.351。交互 +0.088。换成四格都由 9B 提案，分别隐藏选题、查找、两者反馈为 77.275、77.242、77.400。两份反馈的主效应是 −0.121、−0.088，校正区间 −0.338 至 +0.076、−0.252 至 +0.029。各自可以决定是否查，购买日程不同。
- 自主只在休斯敦买 56 次，1 次缺失，55 次同一对象，全部采用，2 个日期有种子改类，相对强自动多数票净变化为 0。保持检索预算的自动组 55 次交付均为不同对象。新实况与跨对象信息都未进入自主最终查询。独立自动中 366 次交付有 364 次跨对象，77.498 对直接学习的 76.460，差 +1.038，24 项校正区间 −0.094 至 +2.209，改对 24、改错 5，精确 p 约 0.0005。独立自动比强自动 +0.256，校正区间 −0.773 至 +1.172。两种独立自动的订单及交付不同。
- 接上早先的两类搜索组合，78.140 → 78.115 ± 0.583，新增 −0.025，校正区间 −0.127 至 0。保持前两轮不变，末轮改同预算自动差 0.000，区间 −0.123 至 +0.126。全部 968 次查询下相对固定常规 +2.303，相对强自动 +0.873，相对同请求自动 +0.838，后者区间 −0.034 至 +1.769。再将前期材料也截齐，77.980 对 77.313，差 +0.666，区间 −0.195 至 +1.600。未达到稳定增益标准。结果在 `paired_sources/cross_report`、`diagnosis/contrast/{crossreport,crossintegration}`。

```bash
bash run.sh test_crosssearch.py
bash run.sh test_crossdelivery.py
bash run.sh value_crosscredit.py
bash run.sh value_crossproposal.py prepare
# 每次实际加载模型前均应确认物理 0 空闲，且是 RTX 3090。逻辑 2 映射物理 0。
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossproposal.py subject --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossproposal.py topic_vectors --physical=0
bash run.sh value_crossproposal.py terms
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossproposal.py phrase --physical=0
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossproposal.py vectors --physical=0
bash run.sh value_crossproposal.py finish
bash run.sh value_crossledger.py
bash run.sh value_crossconfirm.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossconfirm.py subject --physical=0
bash run.sh value_crossconfirm.py terms
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossconfirm.py phrase --physical=0
bash run.sh value_crosssearch.py inputs
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crosssearch.py embed --physical=0
bash run.sh value_crossreturns.py
bash run.sh value_crosssearch.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crosssearch.py select --physical=0
bash run.sh value_crosssearch.py finish
bash run.sh value_crossbind.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_crossbind.py choose --physical=0
bash run.sh value_crossbind.py finish
bash run.sh value_crossdecode.py
bash run.sh value_crossoptions.py prepare
bash run.sh value_crossoptions.py cal
bash run.sh value_crossevaluate.py cal
bash run.sh value_crossfactor.py
bash run.sh value_crossevaluate.py details
bash run.sh value_crossmerge.py cal
bash run.sh value_crossmerge.py compare
```

### 原始提问中的央行会议纪要

核对既有官方发布通知和新闻目录的日期、时间与时区，只取通知中明确指向官方站点的会议纪要附件。例如[2020 年 3 月会议纪要的发布通知](https://www.federalreserve.gov/newsevents/pressreleases/monetary20200408a.htm)及其[正文](https://www.federalreserve.gov/monetarypolicy/fomcminutes20200315.htm)。2019 年初至 2022 年 1 月 6 日已存的 25 条通知对应 25 份附件，465 页均有可提取正文，规范化后 2,004,604 个字符。PDF 和逐页正文仅保存在本地。时间取发布通知、PDF 创建与修改、服务器修改四者最晚，再留一天。对较早的版本只能凭这些线索保守估计。2020 年 6 月会议的文件在同年 10 月修改，不向 7 月的模型显示这版内容。

只计发布后 30 天内、符合时钟的最新会议纪要。两项市场任务各有 445 个前段日期，其中 266 个日期可查到 14 份。校准 148 个中 97 个日期可查到 6 份，额外延迟七天后为 73 个。覆盖日不是独立文件数。这里只是针对真实查询补齐正文，尚未记入上述准确率。

```bash
bash run.sh value_minutesfile.py list
bash run.sh value_minutesfile.py fetch
bash run.sh value_minutesfile.py verify
bash run.sh value_minutespages.py
```

### 训练时先提出检索词，再决定当天查不查

复用上轮 12,403 种有可核实历史的报告、对象和事件组合。在拟合后段，按原有样本量、累计概率收益、分类净收益条件，有 4,178 个有支持。9B 确认过的题目包含 464 种组合，181 种有支持。写了词的题目覆盖 290 种，其中 81 种有支持。前三个搜索结果降到 42 和 10。最后模型同意购买的只剩 6 和 1。这里的支持只描述拟合记录，未保证以后的准确率。

1. 沿用所有已确认或已放弃的题目。训练期只为确认过的题目追加一轮自由写词。把上次拟出的词、结果标识、资料类型和可检索字段交回 9B，允许重新组织搜索语句，不要求列出代码。共 420 个位置，127 个没有题目，293 个可写，去重后 198 条不同提示。单次推理温度 0。主组的 60 个位置有 50 个可写，本次 50 个都给出有效词，初版为 28 个。纽约从 0 增至 6。有效只表示符合格式。
2. 资料描述加入可检索字段。明确命名的报告排在前面，随后按原向量模型返回至多 3 个历史有支持的结果。主组所有位置合并去重后 73 种组合。分别只保留首项、同一核验对象、显式提名、旧查询在新索引的结果，以及原先查询的旧结果。补入统计选题和统计排序，后者也是前三名。实际查询仍可不查、仍可保留。全库自动检索和上一轮最后批准的购买结果直接从原预测读取。
3. 1,067 个校准时点全纳入。前三项是拟题时的目录预算，实际每天新增至多一份当时的报告。主组共省去 700 次，查询 367 次，3 次没有得到新记录，收到的 364 次中 48 次保留原判断，316 次调整概率。交付对照在相同日期、相同记录数下选全库最优历史得分，30 次保留。遮蔽对照保留日程、费用、记录是否存在，不让记录取值改变基础概率。不能将目录搜索的计算成本当成零。

| 训练期校准，七项等权 | 新查询 | 宏 F1 % | 主组减对照，百分点 | 27 项校正区间 |
|---|---:|---:|---:|---:|
| 9B 选题、改词，按旧收益订阅 | 367 | 76.953 ± 0.943 | — | — |
| 固定常规 | 0 | 75.812 | +1.141 | −0.527 至 +3.218 |
| 强自动基础或遮蔽 | 0 或 367 | 77.242 | −0.290 | −1.176 至 +0.465 |
| 同日期同交付量自动检索 | 367 | 77.498 | −0.546 | −1.165 至 −0.029 |
| 全库自动独立决定 | 369 | 77.498 | −0.546 | −1.165 至 −0.029 |
| 原先显式批准后才买 | 56 | 77.192 | −0.239 | −1.112 至 +0.492 |
| 统计选题与统计排名 | 369 | 76.984 | −0.031 | −0.587 至 +0.633 |
| 9B 选题与统计排名 | 270 | 76.835 | +0.118 | −0.416 至 +0.654 |
| 统计选题与 9B 写词 | 369 | 76.972 | −0.020 | −0.474 至 +0.461 |

- 与同交付自动比较，按种子为 −0.965、−0.248、−0.425 个百分点。三种子投票改对 1，改错 4，精确检验 p=0.375。块长 4、8、16 的校正区间上端为 −0.021、−0.029、−0.088。分数区间来自各训练种子宏 F1 差，投票检验统计每个样本的对错，两者衡量的量不同。匹配条件下，纽约和日经分别落后 1.456、1.929 个百分点，其他五项分类分数相同。
- 四格分解相对统计方案的 9B 选题 −0.084，写词 +0.053，六项校正区间分别为 −0.398 至 +0.204、−0.320 至 +0.505。在同样由 9B 执行时，显示以往真实成绩相对隐藏，选题 −0.416，写词 +0.033，分别为 −1.056 至 +0.087、−0.202 至 +0.288。上述区间均只在本轮内控制多重比较。
- 放到旧组合上，宏 F1 从 78.140 降到 77.629，配对差 −0.512，校正区间 −1.366 至 +0.036。旧组合和新增报告都匹配实际交付后，77.516 对 77.493，差 +0.023，区间 −0.827 至 +0.869。舍弃这一增量。扩大写词的覆盖面没有解决选题能否纠错的问题。所有结果只作校准诊断，不解封尾段。

```bash
bash run.sh value_funnelaudit.py
bash run.sh value_funnelask.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_funnelask.py write --physical=0
bash run.sh value_funnelask.py check
CUDA_VISIBLE_DEVICES=2 bash run.sh value_funnelask.py embed --physical=0
bash run.sh value_funnelask.py finish
bash run.sh value_funnelorders.py prepare
bash run.sh value_funnelorders.py cal
bash run.sh value_funneltrial.py cal
bash run.sh value_funnelfactor.py
bash run.sh value_funneltrial.py details
bash run.sh value_funnelmerge.py cal
bash run.sh value_funnelmerge.py compare
```

### 按实际提问补齐附件并核对错配

将已取得的 25 份会议纪要按页切成 11,014 个可定位的段落，记录会议、页号、起止位置、哈希、版本、发布时间和可用时间。和既有的 45,809 条文章及公告按同一种方式查标题、定位原文。共 17,648 种标题向量。只新增缺少的 9,687 个向量。每个时间点只允许当时合格的标题参与匹配，标题相同取最新版本，附件保留发布后 30 天内时间合规的最新一份。普通文档窗口沿用 14 天。档案版本和实际发布时间仍有差异风险。补库覆盖检查只用实际提过的 240 个位置、71 个不同非空主题。

| 标普原请求查会议纪要 | 日期数 | 缺附件时首位为发布通知 | 补库后首位为附件 | 实际不同附件 | 再多等 7 天时命中 |
|---|---:|---:|---:|---:|---:|
| 拟合前段 | 229 | 62 | 152 | 8 | 118 |
| 拟合后段 | 154 | 39 | 77 | 4 | 59 |
| 校准 | 148 | 47 | 97 | 6 | 73 |

这条具体查询在 97 个有可用附件的校准时点都找到原文。但问「利率决定」时也有 24 次把纪要放在第一位，问「会后声明」时有 15 次。纪要可以涉及利率，但不等于当次决定或声明。不能把强制给出首项当成每次都有相符的信息。覆盖检查不评价预测精度。

改为只查上次截止到这次截止之间新到的版本，左闭右开。相邻两个目标的可用时间相同，第二个目标无新增资料，仍保留在计分中。首轮索引遇到纽约 1 处、旧金山 8 处相同截止，已用 `value_issuenext.py` 显式处理，沿用原有前两段索引。已通过基础预测器检验的六项，拟合前、拟合后和校准各有 1,545/1,587、1,025/1,062、1,006/1,025 个目标有新资料。每个任务内，一个版本只能在一个区间出现。两个市场任务可能查阅同一份材料。校准中每个市场任务只有五次新到的纪要。负对照仍只用原有预测。

选题者根据最早时段有支持的标题实例、过去问题和有无真实反馈，自由写必须匹配的标题词和可选排除词。查无结果不会用近义材料填充。对当时命中的具体正文，再让另一次独立提问写支持和反对的检索词，可写未展示的词。选题的反馈是同一标题条件下，两个前后时间段均同向的正文词与预测残差关联强度。词的反馈按早、晚两段分别报告。例子与可见词按覆盖数选，反馈值另设隐藏、错配对照。该方法只改变模型在训练中所见的反馈和检索策略，生成模型本身权重冻结。

```bash
bash run.sh value_appendices.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_appendices.py embed --physical=0
bash run.sh value_appendices.py finish
bash run.sh value_issuequery.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_issuequery.py embed --physical=0
for phase in early fit cal ; do
    bash run.sh value_issuequery.py "$phase"
done
bash run.sh value_issuenext.py early fit cal
bash run.sh value_issuelexicon.py
bash run.sh value_issueask.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_issueask.py subject --physical=0
bash run.sh value_issueask.py terms
CUDA_VISIBLE_DEVICES=2 bash run.sh value_issueask.py phrase --physical=0
bash run.sh value_issueask.py finish
```

### 拒绝、语法失败和没找到材料要分开计数

第一轮 180 个标题位置有 113 个直接照用了示例中的「排除评论」。首版解析器未支持星号和排除词同时使用。保留当时的全部结果。补充解释有明确分隔的星号加排除词，按原意搜索排除那些词后最新的一篇，记为宽泛组。再把当时标题、查到的天数和默认搜索会给出同一结果的天数交回模型，让它写更有区分力的词。新一轮不能用通配符。订阅和读后保留仍从时间顺序的历史收益学习。所有生成只做一次，通用生成日志内的格式计数使用旧的动作语法，本轮是否可执行须看逐条原回复和专用解析器。

- 180 次标题修订用 174 个不同提示，596 个写词位置用 372 个不同提示。其中包括宽泛组缺少的查询。对照还包含统计选题的同一批写词者。统计选题按早期反馈从高到低给不同的选题位置，自动写词按早晚关联同向的较小值优先，接着按合并强度排序。另有不限提案数的自动方案，每个早期标题条件下都尝试 1、2、4、8、12 个词的组合，少于指定数量时取可取部分。
- 当前处理的文字是完整的已归档可见片段，每个词在同一片段内最多计一次。支持和反对方向的总数相减，除以片段数及词数平方根。没有任何检索词出现时原样保留。预测前先按较早分布取秩，再减去原概率能解释的部分。只允许在训练记录支持指定方向时做有界的概率修正。另让读者自由学习方向作对照。每批的订阅和采纳收益都用更早已到期的样本。预约冻结后只读各组实际所需的正文并集。
- 主组 60 个位置，29 个标题格式不合格，另有 7 个查不到过往标题。其余 24 个里 15 个写词格式不合格，7 个没有积累足够的有效调整，2 个历史收益未达原有要求。最后没有一项有充分支持。格式合格的写词加上无历史命中的三个共 12 个。宽泛组有 51 个可执行位置、48 个不同的提案，其中有 5 个位置获得足够训练支持。

| 训练期校准，七项等权 | 查询 | 收到 | 含查询词 | 概率改变 | 宏 F1 % |
|---|---:|---:|---:|---:|---:|
| 强自动基础 | 0 | 0 | 0 | 0 | 77.242 |
| 9B 限定标题、生成正文词 | 0 | 0 | 0 | 0 | 77.242 |
| 同样标题下强制发起查询 | 277 | 85 | 47 | 11 | 77.242 |
| 再移除读后保留权 | 277 | 85 | 47 | 46 | 77.331 |
| 宽泛查询和生成正文词 | 122 | 120 | 72 | 62 | 77.260 |
| 宽泛查询，隐藏两项反馈 | 45 | 45 | 32 | 32 | 76.963 |
| 全部早期标题候选自动检索 | 363 | 302 | 284 | 162 | 76.874 |

「含查询词」是查到的文章中实际命中正文词的个数，并不说明全文回答了问题。没有任何组可将纪要检索命中直接解释为预测增益。主组与同日自动、遮蔽及强自动基础的差值全为零。主组比独立自动高 0.368 个百分点，23 项校正区间 −0.185 至 +1.018，投票改对 11、改错 3、精确 p=0.0574，全部来自不执行这轮查询。相对固定常规的 +1.431 也全部由原有基础贡献。

四格结果依次为统计选题和统计词 76.676，9B 选题与统计词 77.368，统计题与 9B 词 77.118，全 9B 为 77.242。选题与写词的算术效应分别 +0.408、+0.158 个百分点，但四格实际查询 138、77、45、0 次。这个试验不能把净差归因于更好的自主检索。严格条件下显示与隐藏两项反馈均无改类。宽泛组比强自动基础高 0.018，校正区间 −1.572 至 +1.469，5 改对、8 改错，p=0.581。宽泛组加在旧组合上为 78.149，比原来高 0.009 个百分点。暂不修改旧组合，也不按本次分数筛选阈值。

```bash
bash run.sh value_issueground.py prepare
CUDA_VISIBLE_DEVICES=2 bash run.sh value_issueground.py subject --physical=0
bash run.sh value_issueground.py terms
CUDA_VISIBLE_DEVICES=2 bash run.sh value_issueground.py phrase --physical=0
bash run.sh value_issueground.py finish
bash run.sh value_issuemenu.py
bash run.sh value_issueread.py
bash run.sh value_issueloss.py
bash run.sh value_issuecost.py cal
bash run.sh value_issuetrial.py cal
bash run.sh value_issuefactorseq.py
bash run.sh value_issuetrial.py details
bash run.sh value_issuemerge.py cal
bash run.sh value_issuemerge.py compare
```

### 分开识别未发布、没有关键词和信息相反

先只看已结算的拟合记录。首轮限定标题有 12 个可执行条件，所有条件合计 781 个收到材料的时点次，406 次材料中没有检索词。放宽到自动条件后缺词为 19,541 / 63,520。保留未收到时的缺失值，把收到但未出现的频率记为 0，出现正反两者时按净值计算。0 只能说明这篇正文没有提及，不能当成事件没发生。重新估计有变动的列之后，旧限定标题、宽泛和自动候选满足原有订阅与采纳条件的数量分别从 0、5、22 变成 1、8、47。这是训练支持变化。

- 将第一次尝试和早期命中天数提供给同一个 9B，请它写新的标题查询。只在原词组合中找满足早期覆盖下限的最长子集，等长选覆盖日多的，再按字典序。必须一篇标题同时包含所有词，同一天多篇文章的词不能凑在一起。预检发现「forecast hazardous」就属于后一种情况，修正后逐条与实际检索回执核对，并加了穷举对照测试。早期命中不代表语义等价。一个例子是政策相关检索命中的其实是解除特定银行监管措施的公告。
- 180 个提案用 174 个不同提示。主组 60 个位置中，28 个不缩短也有历史命中，15 个不缩短就达到覆盖下限，缩短后可用共 55 个。再让写词者分开写支持和反对的词，去掉共有词。760 个位置共 470 个不同提示。主组 22 个位置两侧没有剩余区分词，33 个位置可用，去重后 26 个不同条件中 3 个在拟合后段有足够支持。正文依据仍是词出现率，不解析数值、条件、否定关系或事件真假。保留旧的 1,629 列和查询内容，补 440 个条件。各组共需 3,698 个校准时点与查询的组合，487 个直接读取以前的返回记录。
- 在 1,067 个校准时点主组不查 902 次，查 165 次，未交付 40 次。125 次交付都改变概率，67 次包含查询词，58 次按未出现处理。20 个时点至少一个种子改类。按纽约、旧金山、日经分开，是 45、51、69 次查询，其他四项保持原预测。遮蔽组保留预约、资料是否送达和费用，正文不能对原概率施加调整。

| 七项等权，训练期校准 | 询问 | 交付 | 扫描片段 | 宏 F1 % | 主组差，百分点 | 同组 26 项校正区间 |
|---|---:|---:|---:|---:|---:|---:|
| 新选题与写词 | 165 | 125 | 1,256 | 77.288 ± 0.921 | — | — |
| 固定常规 | 0 | 0 | 0 | 75.812 | +1.477 | −0.339 至 +3.666 |
| 强自动基础或遮蔽新返回 | 0 或 165 | 0 或 125 | 0 或 1,256 | 77.242 | +0.046 | −0.706 至 +0.877 |
| 独立全库自动 | 369 | 356 | 13,269 | 76.437 | +0.851 | −0.109 至 +1.871 |
| 同日自动 | 165 | 159 | 5,310 | 76.917 | +0.371 | −0.545 至 +1.416 |
| 同日同交付片段数自动 | 165 | 125 | 1,256 | 77.230 | +0.059 | −0.734 至 +0.917 |
| 同篇同词数，统计写词 | 165 | 125 | 1,256 | 77.232 | +0.056 | −0.797 至 +0.825 |
| 同一查询，没出现关键词就拒绝 | 165 | 125 | 1,256 | 77.209 | +0.079 | −0.226 至 +0.392 |

同交付自动对照 165 个位置都找到了片段数相同的替代项，是事后用交付量做的机制对照，不保证字符数或推理开销相同。独立自动比较，主组多数票改对 21、改错 9，精确 p=0.0428。同交付自动比较为 5、7，p=0.7744。强自动基础比较为 4、7，p=0.5488。分任务宏 F1 从基础的 74.526、87.111、64.453 变到纽约 75.445、旧金山 85.669、日经 65.297。合入旧组合后 78.140 → 77.948，三个种子都下降。保留旧组合。

四格顺序为两项统计、仅 9B 写词、仅 9B 选题、两项 9B，分别 76.751、77.172、77.368、77.288。平均效应为选题 +0.366、写词 +0.171，交互 −0.501。另把四格都交给 9B，分别隐藏两项、只展示写词反馈、只展示选题反馈、展示两项，得 77.114、76.988、77.374、77.288。反馈效应分别为选题 +0.280、写词 −0.106。以上六项的组内校正区间全部跨零。训练效果与是否交给模型是两个不同问题。结果见 `linked_issues/rewrite`、`diagnosis/contrast/recurring/factor` 和 `diagnosis/contrast/recurcombine/paired`，依旧没有使用尾段答案。

```bash
bash run.sh value_issuemissing.py
bash run.sh test_recurring_article.py
bash run.sh value_recurask.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_recurask.py subject --physical=0
bash run.sh value_recurask.py terms
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_recurask.py phrase --physical=0
bash run.sh value_recurask.py finish
bash run.sh value_recurmenu.py
bash run.sh value_recurread.py
bash run.sh value_recurcost.py cal
bash run.sh value_recurtrial.py cal
bash run.sh value_recurfactor.py
bash run.sh value_recurtrial.py details
bash run.sh value_recurmerge.py cal
bash run.sh value_recurmerge.py compare
```

### 将外部问题从单个对象扩展到一组对象

单个机场的观测和整座城市的降雨标签可能不同。先把问题改成「这个现象在同一组可观测对象中是否普遍」。复用前面每份报告对各对象后续事件的逐批预测，按指标分别求平均。只查一份当前报告，不允许把后来汇总的实际结果当成特征。预测时能估计的对象与后来确实有观测的对象可能不同。报告能否预估这一现象的描述统计只比较二者共有的部分。日期仍按原始资料截止时刻，不调整题目日期、答案或结算时间。

- 在较早和较晚两段拟合记录，纽约「任意强度雨」的对象平均比例相对历史频率的平方误差减少 0.060、0.068。旧金山「中到大雨」则从 +0.003 到 −0.004。检验的是外部观测本身。用于提问的数字只取最早段，不含后段这些诊断数值。
- 最早段分成前后两部分，分别估计已结算的群体现象扣除原预测可解释部分后，和两类残差差值的关联。原提案都用旧的隐藏反馈版本。让 9B 为相反两种结果分别写自然语言描述。用 Qwen3-Embedding-0.6B 与外部事实表匹配，取相关度差、减去均值并按绝对值之和标准化。相同问法直接抵消。三种反馈共 180 个提示。真实组 60 个位置中 9 次明确放弃，正反配对后 10 个位置缺一侧，12 个位置相消，另 6 个没有够用的记录。两边共享题目，60 个位置不能视为 60 个独立样本。
- 先在最早段第一部分估计原预测对该指标的解释量，再在第二部分比较按原估计与加入外部报告后的平方损失，供写词者修订查询。主组、隐藏、错配反馈可继续写词的位置为 32、10、34。七种条件 204 个位置用 190 条不同提示，主组 32 个都有合格回复。按报告及可检索字段匹配，保留前三项。并用同样的原文向量、早期关联和报告表现建立自动对照。全库自动还能选择任一单个指标的两个方向。查询的对象是当时可见的观测、预报、行情和周报。未证明报告包含语句中涉及的所有额外条件。
- 每个拟合后段的时间块仅从已结算样本估计两个量，群体现象向对应类别提供多大增量，以及当前报告对该现象可预测部分的可信比例。后者限于 0 至 1。最后由更早的历史概率损失和净改对数决定是否查询和读后保留。再做直接用标签学习方向、按训练时点错配外部监督、同一天和同交付量的对照。

| 全部校准时点，七项等权 | 查询 | 交付 | 修改概率 | 宏 F1 % | 主组差及 27 项校正区间，百分点 |
|---|---:|---:|---:|---:|---:|
| 9B 选题和搜索词 | 169 | 169 | 141 | 77.041 ± 0.616 | — |
| 强自动基础 | 0 | 0 | 0 | 77.242 | −0.202 [−1.433, +0.635] |
| 全库自动 | 367 | 364 | 331 | 77.706 ± 0.645 | −0.665 [−1.986, +0.302] |
| 同日同交付自动 | 169 | 169 | 156 | 77.408 ± 0.671 | −0.368 [−1.498, +0.232] |
| 统计选题和写词 | 244 | 242 | 192 | 77.443 | — |
| 统计选题、9B 写词 | 253 | 251 | 208 | 77.522 | — |
| 9B 选题、统计写词 | 169 | 169 | 99 | 77.300 | — |

与同日自动比较，169 次都匹配到相同费用，底层记录均为 42,436。改对 2、改错 6，精确 p=0.289，三种子差均为负。实际查询只在两项金融任务发生。主组标普 44.386、日经 65.303，对应强自动基础为 46.650、64.453。其余五项分类沿用原预测。相对固定常规 +1.229，校正区间 −0.913 至 +3.788。把这轮查询加到旧组合，78.140 → 77.934，差 −0.206 [−1.159,+0.453]。不替换原组合。

选题、写词平均生成效应 −0.312、−0.090，历史反馈效应 −0.210、−0.116。六个效应的校正区间均包含零。一个失败例子是两种相反结论都在询问有无排除小雨的降雨报告。将语句相似度直接相减，会使问题消失，或者因微小措辞差异给未提到的雪很大权重。原始问题、组合系数和检索记录分别见 `paired_sources/cross_report/breadth`，比较见 `diagnosis/contrast/breadth/factor` 和 `diagnosis/contrast/breadthunion/paired`。

```bash
bash run.sh test_reach_surveys.py
bash run.sh value_reach.py learn
bash run.sh value_reach.py audit
bash run.sh value_reachask.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_reachask.py subject --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_reachask.py embed --physical=0
bash run.sh value_reachask.py finish
bash run.sh value_reachcontrast.py
bash run.sh value_reachwrite.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_reachwrite.py write --physical=0
bash run.sh value_reachwrite.py check
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_reachwrite.py embed --physical=0
bash run.sh value_reachwrite.py finish
bash run.sh value_reachmenu.py
bash run.sh value_reachread.py
bash run.sh value_reachcost.py cal
bash run.sh value_reachtrial.py cal
bash run.sh value_reachfactor.py
bash run.sh value_reachtrial.py details
bash run.sh value_reachmerge.py cal
bash run.sh value_reachmerge.py compare
```

### 固定 9B 输出，区分相关性和作用方向

保留上述 180 条选题提示和 190 条不同的写词提示及回答。将正反两个问题中较高的相似度用于衡量关注程度，扣除有历史观测的各项均值，只留正部分。由两段更早记录中现象与类别残差差值的平均关联估计方向。只训练发生变化的读取规则，保留原始检索候选、日期约束和对照预测。先固定已付费查询，再单独重学是否付费以及选择哪种查询。两轮均未更新 9B 权重。

| 七项等权，校准 1,067 个时点 | 宏 F1 % | 比较对象 | 差值及 35 项校正区间，百分点 | 改对 / 改错 |
|---|---:|---|---:|---:|
| 固定旧请求，只改解释 | 77.099 | 原方法 77.041 | +0.058 [−0.148,+0.308] | 1 / 0 |
| 同时重学请求 | 77.451 ± 0.440 | 固定旧请求 | +0.353 [−0.522,+1.588] | 7 / 9 |
| 同时重学请求 | 77.451 | 固定常规 75.812 | +1.640 [−0.111,+3.879] | 21 / 21 |
| 同时重学请求 | 77.451 | 强自动基础 77.242 | +0.209 [−0.526,+0.950] | 8 / 11 |
| 同时重学请求 | 77.451 | 同日同费用自动 77.706 | −0.254 [−1.105,+0.440] | 8 / 14 |

主组和同日同费用自动各 363 次请求，均交付 360 次，底层记录各 42,627，修改概率 337、330 次。主组 37 个时点至少一个种子的分类变化。与匹配自动对照的精确 p=0.286。自由安排的全库自动请求 367 次，宏 F1 也是 77.706。宏 F1 按任务和类别等权，改对改错按样本多数表决，两者可不同向。统计/统计、统计/9B、9B/统计、9B/9B 四格分别 77.443、77.522、77.519、77.451。选题生成、写词生成的平均边际值为 +0.003、+0.006，向二者提供历史反馈的边际值为 +0.073、+0.032。四者的校正区间均包含零。加入原组合得到 77.902，对原组合 78.140 为 −0.238 [−0.759,+0.280]。不采用。三种子是基础预测器的不同训练种子。开发期结果包含多轮尝试，不构成独立验证。

原始逐项结果见 `trials/focus/cal`，配对与交互见 `diagnosis/contrast/focus/factor`。复用前一节产物。

```bash
bash run.sh test_focus.py
bash run.sh value_refocus.py
bash run.sh value_focusread.py
bash run.sh value_focuscost.py cal
bash run.sh value_focustrial.py cal
bash run.sh value_focusfactor.py
bash run.sh value_focustrial.py details
bash run.sh value_focusmerge.py cal
bash run.sh value_focusmerge.py compare
```

### 将 9B 提到的通胀新闻落实为可追溯的历史记录

此前 60 个问题位置中有 12 个提到通胀。增加[克利夫兰联储历史即时预测](https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting)的[按月数据](https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json?sc_lang=en)，按发布日期截取 2018-12 到 2022-01-06，共 780 个日期、5,146 条估计及 144 条实际公布值。区分消费价格、核心消费价格、个人消费支出价格和核心个人消费支出价格的季调月环比。仅用条目自己的日期。图表插入额外轴标签，直接按序号对齐会把一些公告移到发布日前。按纽约当地当日结束再延后 24 小时，严格早于预测时刻才能使用。

对其中 36 条消费价格公布值，发布时间所在日期均与原定日历一致，按[费城联储当月历史版本](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/pcpi)的同版两个月指数算出的涨幅都与记录吻合。该检查不证明其他三个序列及逐日估计都未事后修订。原站可能滚动更新，下载内容须与记录的摘要一致，若变化需有原版归档或另行建版。校验表见 `price_notices/editions.csv`。数据覆盖和核对结果本身不能说明预测有改善。

```bash
bash run.sh test_vintage.py
bash run.sh value_vintage.py acquire
bash run.sh value_vintage.py check
bash run.sh value_vintage.py seal
```

### 先检查一个现象，再找第一条解释不了的内容

开发期登记，以下方案在查看本轮校准分数前固定。继续保留常规背景和此前强自动起点。仍按训练早段拟合案头问题、后段逐批学何时付费和是否采纳的顺序执行。每个候选只涉及一个或两个外部读数，可以都不查。两个读数必须来自不同的台站记录、工具或指标，可能同属一家发布机构。不同对象不保证统计独立。

1. 列出每个时点允许看到的字段。消费价格等四个指标各增加当月估计、同月上次以来和首次以来的变化、上月仍未公布时的估计、上一次实际公布的涨幅及其与公布前最后估计的差。估计限五日内、已公布值限 35 日内。比较两个版本计两份。全部日期用档案中的可用时间，严格早于预测截止。未发布不置零。案头阶段需要早段至少 32 次有效记录，且在其前后两部分各有至少 16 次并且有变异。新增 24 个字段均能进入两项金融任务。其余任务没有足够早期记录，不可用它们写反馈。
2. 分别估计每个读数与原预测无法解释的两类别残差差值之间的相关性。反馈按同类指标对报告对象取等权平均。九十亿参数模型在 60 个位置分别看真实、隐藏或移位的数字，给出自由选题或拒绝。按文本向量相似度找到一个报告对象的一项读数。第二轮将第一条的内容从其他读数中回归掉，提供剩余关联，并让同一模型自主写追问的检索词。它还可以拒绝。用同一词表、不同反馈方式以及无语言生成的数值策略作交叉消融。实际用于匹配的自由词不限制为预列指令。没有在本轮更新 9B 参数。
3. 第一轮共 180 条不同提示。真实反馈 60 个可解析，隐藏反馈 39 个可解析、3 个明确停止、18 个不合格式（其中包含用其他句式表示的拒绝）。第二轮有 336 个可提问位置和 291 条不同提示，主组 54 个可解析，其余六个没有合格第二对象。各类提示只生成一次。相同的历史分数会重复出现在多个提示中。
4. 在每个较晚的拟合块前用已结算样本学习读数的秩分数和给定原预测的剩余量。第二次对第一条做条件回归。重复或常数的第二条没有额外证据。学习各自对分类概率的修正，合并后的对数概率增量每维最多 log 2。按更早的实际纠错和概率损失决定是否购买，按读到的方向决定采纳比例。另以同样第一条为起点，评估第二条在该方向有没有额外回报。只有第一条已到且追问有额外价值才付第二次费用。天气、金融与医疗共用这套规则。
5. 主组预订 282 个首查，45 个计划追问均属于纽约，按第一条的方向决定是否执行。全库自动为 369 和 253。做自主安排和固定同日预算两种比较。后者会看已安排的次数，匹配实际交付还会看目录可用性，只能作诊断。强自动可以选择全部单项以及每项之后按历史关联最强的其他对象，两个方向的相关性取绝对值较小者，同号优先。另报单项、停搜、遮蔽、过期资料和无通胀读数等消融。原始训练期校准已多轮用于开发。只报告本轮预先指定的比较，不能据此证明泛化。

**语义边界。** 主组 36 个金融选题全部提到通胀。追问涉及 18 条雷达、7 条股指期货和 29 条央行记者会或演讲。当前小目录只有地面观测、天气预报、基金、通胀和少量周报。自由词可以落到近似读数，但不能说真正取到了上述雷达、合约或讲话。此版用于量化这种失败。即使按可用性完全对齐，也不能把近似匹配收益解释为回答了原问题。目录见 `paired_sources/cross_report/readings`。预订锁定在 `requests/cal`。

```bash
bash run.sh test_wire.py
bash run.sh test_wireread.py
bash run.sh value_pricewire.py
bash run.sh value_wirelearn.py
bash run.sh value_wireask.py subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_wireask.py subject compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_wireask.py subject embed --physical=0
bash run.sh value_wireask.py subject finish
bash run.sh value_wireask.py phrase prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_wireask.py phrase compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_wireask.py phrase embed --physical=0
bash run.sh value_wireask.py phrase finish
bash run.sh value_wiremenu.py
bash run.sh value_wireread.py
bash run.sh value_wirebuy.py cal
```

### 逐次收费与近似匹配的结果

先只读订购的第一条，按它对原来首选类别的作用方向核对历史收益，再决定是否订购第二条。把后者的回报与同样第一条的回报相减，对同方向至少 12 个有作用的记录，要求概率损失有净改善且净改对数非负。第二条缺失或不可估计时单独判断第一条的作用。所有方法都有拒绝修改的权利。每个分配样本都保留，同一截止时间的多条任务记录不另作独立证据。以下请求量以实际字段为单位，金额以提供该字段需要的原始记录条数计，单张表与分钟序列的处理费用并不等价。

| 方法，1,067 个校准时点 | 首查 / 追问 | 交付 | 宏 F1 % | 主组差和校正区间，百分点 |
|---|---:|---:|---:|---:|
| 9B 自主组合 | 282 / 44 | 297 | 77.116 ± 0.636 | — |
| 固定常规 | 0 / 0 | 0 | 75.812 | +1.304 [−0.310,+3.258] |
| 强自动起点 | 0 / 0 | 0 | 77.242 | −0.127 [−0.573,+0.215] |
| 全库自动 | 369 / 125 | 474 | 76.711 ± 0.915 | +0.405 [−1.129,+2.124] |
| 同日同请求数自动 | 282 / 44 | 315 | 77.461 | −0.345 [−1.629,+0.563] |
| 再匹配交付和费用 | 282 / 44 | 297 | 77.474 ± 0.521 | −0.358 [−1.591,+0.522] |
| 相同首查后停止 | 282 / 0 | 256 | 77.159 | −0.043 [−0.224,+0.081] |
| 旧全库自动 | 不同检索协议 | — | 77.706 | −0.590 [−1.459,+0.178] |
| 旧联合检索 | 不同检索协议 | — | 78.140 | −1.025 [−2.142,−0.097] |

主组未订购 785 个时点，找不到任何读数 26 个，取回后不采用 113 个，改变 143 个时点的概率。8 个时点至少有一个种子改类。匹配交付时双方各消费 376 条原始记录，282 个首查有 280 个找到同费用的自动候选，其余两个保留主组。这 280 个不一定换了读数。相对匹配组多数票改对 5、改错 8，精确 p=0.581，三个种子差都为负。全库自动不限费用时所取原始记录多达 57,336 条。匹配比较更能说明问题。按 8 个时间单位分块，主比较 24 项校正。具体三种块长及指标在 `diagnosis/contrast/reading/factor` 和 `secondary`。

| 校准任务 | 宏 F1 % | 曲线下面积 % | κ×100 | 平衡准确率 % | 同费用自动宏 F1 % |
|---|---:|---:|---:|---:|---:|
| 纽约 | 74.303 | 84.19 | 49.00 | 78.02 | 76.100 |
| 旧金山 | 87.111 | 89.86 | 74.23 | 88.12 | 87.748 |
| 休斯敦 | 79.689 | 85.37 | 59.50 | 79.05 | 79.762 |
| 标普 | 46.650 | 67.21 | 30.44 | 47.94 | 46.650 |
| 日经 | 64.453 | 79.68 | 41.68 | 60.08 | 64.453 |
| 死亡率，负对照 | 89.593 | 97.42 | 79.23 | 89.47 | 89.593 |
| 阳性率 | 98.012 | 99.90 | 96.02 | 98.28 | 98.012 |

- 数值/数值、数值/9B、9B/数值、9B/9B 分别为 76.637、76.381、77.161、77.116。两步生成平均贡献 +0.629 [−0.141,+1.415]、−0.151 [−0.456,+0.178]。向选题与写词提供反馈为 +0.016 [−0.427,+0.425]、−0.237 [−0.836,+0.255]。六项校正后均不可靠。隐藏反馈时拒绝率也变了。
- 屏蔽所有通胀读数、只把这类读数延迟一周，两组和主组的宏 F1 完全相同。实际买了 89 次，收到 75 次。遮蔽时标普有 59 个概率改变，三个种子没有一个改类，日经根本没有购买。词句相同但针对没有通胀资料的目录重新检索，主组比该组高 0.273 [−0.426,+1.329]，不能归因为具体数据内容。连首查在内所有新增读数都遮蔽时精确回到 77.242。
- 44 次追问只有纽约取回 41 次，影响其中 41 次的概率，4 个时点至少一票变化，多数表决净改对为零。所有 18 个天气追问都要雷达，但上述目录没有原始雷达，不能解释为雷达不提供信息。未采用该方案。

```bash
bash run.sh test_wireaccess.py
bash run.sh value_wiretrial.py cal
bash run.sh value_wirefactor.py
bash run.sh value_wiretrial.py details
```

### 按实际问题接入雷达、合约和全文，再看同一次追问

保留上轮所有原始提案、预订时点和资料版本。补充目录接入本项目已经核对时钟的档案，详见前文。无需再次下载或调用 9B 生成这些问题。

- 三个城市各有 1,028 个截止时刻同时匹配截止前 150 和 30 分钟的 [IEM 雷达拼图](https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/)。在近期一帧上提供多个距离和强度的覆盖比例、邻近程度，另有两帧差值和移动情况。只按回波校验，不能证明地面雨雪性质。可用时间距截止至少 600 秒。
- 680 个美国交易时刻有 [ES、NQ 价格和成交量的历史分钟记录](https://huggingface.co/datasets/syncster-data/historical-market-data/tree/eff0dac55d843b3b83caec819efa213021a3e3e5)。只允许带缓冲的已结束窗口。651 个时点有[新交所日经 225 期货](https://www.sgx.com/zh-hans/research-education/derivatives)新公布的可比日表。不能把日表写成实时变动。
- 只在新文档首次可用时与可见前一篇比较。全部金融日历里有 24 个记者会逐字稿更新及 25 个准备讲稿更新。逐字稿、讲稿分开，在完整正文上算新增词比例、对应词频占比和词频分布的总变差。原文在本地，三个统计量未完整回答索取全文的请求。两个提案时段分别只有 5、4 份逐字稿和 6、4 份讲稿，不足以训练独立字段。
- 同一版出现在多天也只算一个版本检查学习资格。要求两个早期时段各至少 16 个不同发行编号。可用通胀字段由 24 个降至 16 个。读数回归仍按原始时点估计，重复版本不能视为独立试验。补库前后的问句完全不变。60 条真实选题有 1 条改变第一返回，54 条追问的返回全部改变了。23 个位置的两条读数同时符合历史数量条件。
- 另外用 9B 隔离检查检索结果是否能回答原问题。去重后 188 个匹配与 16 个构造样例。构造样例只有 9 个判对，7 个可回答例未判为准确。主组的追问被判为准确的从 1 个增为 12 个，其中把单帧邻近程度当成移动的误判也在内。只作消融，不充当真值。保留原判决与理由在 `readings/supplements/correspondence`。

| 训练期校准，七项等权 | 实际首查 / 追问 | 宏 F1 % | 主组减该行及 33 项校正区间，百分点 |
|---|---:|---:|---:|
| 扩库后自主重学 | 259 / 0 | 77.224 ± 0.650 | — |
| 固定常规 | 0 / 0 | 75.812 | 主组 +1.413 [−0.212,+3.467] |
| 强自动起点 | 0 / 0 | 77.242 | 主组 −0.018 [−0.423,+0.268] |
| 扩库后全库自动 | 369 / 118 | 76.637 ± 0.599 | 主组 +0.587 [−0.688,+2.116] |
| 同日同交付自动 | 259 / 0 | 77.245 ± 0.652 | 主组 −0.021 [−0.970,+0.729] |
| 只允许通过 9B 判定 | 24 / 0 | 77.224 | 主组 0 |
| 扩库前近似匹配 | 282 / 44 | 77.116 | 主组 +0.108 [−0.063,+0.379] |
| 固定上轮订单，换成实际雷达 | 282 / 44 | 76.980 ± 0.633 | 换料相对原订单 −0.136 [−0.984,+0.499] |

重学后，主组的 259 次请求中有 233 次收到，120 个时点修改，113 次收到后拒绝，26 次缺失，未使用新增来源。匹配对照实际获得 73 个新增读数。双方各 312 条底层记录。多数表决主组相对匹配自动改对 6、改错 4，精确 p=0.754。平均生成选题 +0.676 [−0.085,+1.455]，写追问 −0.089 [−0.363,+0.096]，两步是否提供反馈的边际值均为零。选题生成的四格保留旧统计首查，避免把改变统计候选与写检索词混为一项。

单独固定上轮实际订单。对每个旧订单核对同一读数对应的所有问句能否唯一还原新的请求，首查必须相同。44 个纽约追问在新库命中 43 次雷达，老库命中 41 次近似报告。多数表决改对和改错各 6 次。按新交付与费用匹配另一组自动，宏 F1 低 0.171 [−1.491,+0.990]，改对和改错各 9 次。纽约宏 F1 旧值 74.303、固定订单换材料 73.351、自主重学 75.061。后者完全没追问，不能算成追问有用。七项全量详见 `trials/reconciled/cal` 和 `diagnosis/contrast/reconciled`。不替换已有联合检索结果。

沿用前文雷达、分钟、结算表、央行文本和原选题产物。原拟合记录按字段编号和顺序核对，复用 5,012 个，新增 1,274 个。首次汇总时负对照列顺序不同，未进入统一评分。保留原目录 `trials/rematch` 的六项，按名称校验后仅补一项。以下使用按名称组装的入口，从头运行也无需先制造中断。

```bash
bash run.sh test_unmet.py
bash run.sh value_unmet.py
bash run.sh value_contact.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_contact.py embed --physical=0
bash run.sh value_contact.py finish
bash run.sh value_admit.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_admit.py judge --physical=0
bash run.sh value_admit.py finish
bash run.sh value_expanded.py
bash run.sh value_booked.py rematch catalogue
bash run.sh value_booked.py rematch learn
bash run.sh value_booked.py rematch cal
bash run.sh value_repack.py cal
bash run.sh value_subfactor.py
bash run.sh value_repack.py details
```

### 按既有预测的误差学习有方向的触发条件

上一版只有 23 个位置具备两条可学习资料，主组没有实际追问。此处先看一个可重复回答的问题是否值得付费。首轮选题阶段产生自由语言问题。写词者在候选结果上明确测量方向。实际付款只取一项条件，不要求模型现场猜未来数字。

- 在每个可学习的服务中，把单位和字段相同、早期发布记录充足的对象编成一组。只读上个服务时点以来的更新，一个机构的多次等价提问不累加。某类只有一站或一个指标时同样处理。先按各对象过去的秩标准化，用先前的原概率及其平方估计可解释的部分，剩余量截到正负 2 内再对可用对象求平均。方向看这个平均剩余量高于或低于零。不能把“比原预测条件下预期的值更高”说成“比昨天更高”。
- 对类别 A → B，只保留预定方向上的偏差。估计一个非负的费舍尔更新系数，修正 A、B 的对数概率分量，每边最多 log 2。最早段分两部分，第一部分拟合，已结算的第二部分向选题者提供两种方向合计的概率损失改善、改对和改错票数。三个种子的票不能当成独立样本。旧想法固定取上一版未给两步反馈的提案。选题者不知道校准时点的收益。
- 9B 写自由主题，按语义召回最多 6 个可度量条件。写词者分别看到读数偏高、偏低的历史得失，写方向和自由关键词，或明确放弃。二次匹配只在本次召回中重排，另作全库重查。两步都提供真实、隐藏或错位反馈。纯统计方案依同一份回放排名，统计主题也能让 9B 写词。自动全库能在全部合格字段与两个方向中任意选择。复现仍使用同一个 9B 和 Qwen3-Embedding-0.6B，未改权重。
- 后段按时间批次重估，分别学是否查询和取回后保留多少修正。先问在有界修正下至少一个种子是否可能从 A 变到 B。只允许历史概率损失和纠错两项共同支持的购买。学习的意愿乘以语义名次的倒数，重复命中取最大值。1,568 条不同规则在后段有 87 条通过总体条件，38 条历史净纠错大于零。全库自动直接使用意愿。一个规则可能有多个对象，实际费用仍按查过的记录统计。
- 比较各自安排、同一时点、再匹配实际返回对象数和底层费用、再匹配对象编号。只有后两项查看目录可用性，均为诊断。另看同一字段只换方向、方向不变只换词序、原方案只拿第一个匹配、不用查询筛选、直接接受测量、遮蔽所有测量时的结果。条件的最终含义以实际返回字段为准，不能把问句提到而未返回的细节写进结论。所有样本保留，死亡率不训练，不用校准结果拟合这些规则。

```bash
bash run.sh test_eventsense.py
bash run.sh value_eventsense.py
bash run.sh value_sensepay.py
bash run.sh value_senseask.py subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_senseask.py subject compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_senseask.py subject embed --physical=0
bash run.sh value_senseask.py subject finish
bash run.sh value_senseask.py phrase prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_senseask.py phrase compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_senseask.py phrase embed --physical=0
bash run.sh value_senseask.py phrase finish
bash run.sh value_sensemenu.py
bash run.sh value_senseorders.py cal
bash run.sh value_sensetrial.py cal
bash run.sh value_sensefactor.py
bash run.sh value_sensetrial.py details
```

### 有方向的提问究竟改对了几次

只在原训练期 1,067 个校准目标上分析。40 行包括原有 9 个参照，合计 31 组本次查询和干预。下表差值为主组减对照，单位为百分点。配对时间块长度 8，区间按本次 18 项直接比较校正，精确 p 按多数票单独列出。

| 对照 | 七项宏 F1 | 差值 | 校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|
| 原固定常规 | 75.812 | +1.443 | −0.086 至 +3.290 | 18 / 16 | 0.864 |
| 搜前强自动或遮蔽读数 | 77.242 | +0.012 | −0.313 至 +0.553 | 1 / 2 | 1.000 |
| 本轮自动自定日期与方向 | 76.243 | +1.011 | +0.050 至 +2.031 | 21 / 4 | 0.001 |
| 同日自动 | 76.479 | +0.775 | +0.012 至 +1.627 | 17 / 3 | 0.003 |
| 同日同费用同返回量自动 | 76.889 | +0.365 | −0.045 至 +0.769 | 9 / 0 | 0.004 |
| 先前较强的全量数值自动 | 77.706 | −0.451 | −1.347 至 +0.404 | 8 / 12 | 0.503 |
| 先前两类查询组合 | 78.140 | −0.886 | −1.896 至 +0.018 | 5 / 13 | 0.096 |

- 主组 77.255 ± 0.716，三个种子分别为 76.932、78.075、76.757，曲线下面积 86.226。选题 60 个位置中 6 个放弃，另有 22 个写词时停止。108 次查询中 10 次没有更新，98 次成功，消耗 372 条底层记录得到 296 个读数。39 次方向符合，38 次改概率，60 次读后保留。6 个日期有分类改变，全部在日经。改对改错按多数票，不能将 6 个日期解释成 6 次有效纠错。遮蔽保留查询日程、记录开销和元数据，派生修正归零。
- 生成与反馈是两个干预。相对于统计方案的二乘二平均贡献，选题 +0.356，含方向的写词 +0.171。分别隐藏历史反馈后的平均贡献是选题 −0.087、写词 +0.099，六项校正区间均未严格排除零。保留方向和拒绝权，只撤掉写词后的语义重排，差值恰为 0。强制每个可学习样本查询 1,025 次，降低 1.134。只按历史意愿忽略可纠错机会，538 次查询的宏 F1 与主组相同。
- 回到较早的拟合账本。9B 提出的 125 条不同方向规则中，57 条在早期展示的回放中降低误差，16 条在下一段采用后降低误差，两次均为正只有 10 条。4 条通过原总体资格，仅一条历史净纠错为正。全库 26,961 个规则与时点的实际采用组合，只有 6,831 个符合最终购买前的可改判条件。只在可改判条件下核对概率收益和净纠错同时为正，全库有 49 条，原 9B 覆盖 4 条。上述训练计数包括相关的反事实，不能充当独立样本。后续需要在相同机会下量化纠错，且防止小样本偶然成功驱动选题。
- 逐项分数、收据、按块长 4、8、16 的区间和四格比较见 `trials/sensereplay/cal`、`paired_sources/cross_report/readings/supplements/exceptions/responses/cal`、`diagnosis/contrast/sensereplay/{factor,secondary}`。这轮的优势主要来自少犯错，不能证明检索词独立有效。未读取尾段结果。

### 用相似预测下的反例区分检索对象

先固定原强自动判断、题目与输入时钟，对相同预测提前量的历史记录做匹配。提前量定义为名义起点减预测截止，不能恢复历史记录里所有时钟误差。对每对不同结果，按预测概率的巴氏系数从高到低逐对配对，在这一对类别内一个日期只能用一次。反向问题共用原配对。只计有双方测量的配对，弱相似及先验明显偏向特定分配的配对连续降权。

令两日分别实现 B 和 A，原预测相对赔率的对数差为 u，未被原预测解释的外部读数差为 x。条件模型让 B 在第一日实现的概率为 sigmoid(u + 2βx)。按零点的一次正则化更新估计 β，检索方向若与符号不合则放弃，两个类别对数增量各不超过 ln 2。参与训练的较早记录在当次截止前已经结算，最终检索不读取未购买的读数。

1. 在较早的两段分别向 9B 展示历史配对读数偏高和偏低次数。模型可替换先前的问题或停搜。取最相关的六个字段，用第二段的机会内回放展示收到几条、概率损失下降多少、平均改对改错。写词者决定方向，自由写所需对象和一个易混对象，也可不写后者或全部放弃。把两条搜索词的向量之差用于整个目录的重排。词向量来自相同的本地嵌入模型，已存档的目录向量直接复用。有六条候选不等于每次都付款六次。
2. 拟合后段按时间顺序重估，继续从先前同方向读后收益学习保留原预测。只有在可达指定类别的历史时点才给查询记收益。仍要求有足够的读数采用历史，且局部和总体收益同为正、结算净纠错非负。日程依据意愿乘检索倒数名次决定。同一假设的重复提案只计最好名次。付款后没有读数、方向不符、保留时精确回退。
3. 仅拟合历史的 1,568 个条件中，442 个在早期两段都有正向的加权配对差。在后续所有可用机会里直接采用这些条件，三种子的平均净纠错合计为 −64，按历史学习读后保留为 −22.33。它们是可重叠的候选，不能按每条都付费来评价实际方案。由此保留“不搜”和“拿到也不改”两道决策，同时核查强制查询和强制采用。
4. 测试双重消融。第一组用隐藏或错配反馈替换两次反馈。第二组将选题和写词分别替换为配对统计方案。统计选题按两段同向且较弱的那次证据排序，数值方向按两段符号，未同向时并列取高。补做全部自动、同日自动、同日等收据自动、同日等收据等发布者自动、只用正向词、只用选题、原查询、同一读数换方向、遮蔽及旧强基线。等收据对照事后看目录元数据。所有条件同一批日期。主结果和两组四格效应分别校正，仅作开发分析。

```bash
bash run.sh test_twincases.py
bash run.sh value_twincases.py
bash run.sh test_twinask.py
bash run.sh value_twinask.py subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_twinask.py subject compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_twinask.py subject embed --physical=0
bash run.sh value_twinask.py subject finish
bash run.sh value_twinask.py phrase prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_twinask.py phrase compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_twinask.py phrase embed --physical=0
bash run.sh value_twinask.py phrase finish
bash run.sh test_twinorders.py
bash run.sh value_twinorders.py cal
bash run.sh value_twintrial.py cal
bash run.sh value_twinfactor.py
bash run.sh value_twintrial.py details
```

### 追溯近邻检索真正交付的字段

用 `bash run.sh value_twinaudit.py` 从查询、日程和收据逐一核对，不读标签。180 个选题提示和 344 个不同写词提示对应训练期校准的 42 行分数，含 9 行旧参照。原通用记录器的单串格式不接受竖线，故记录 197 条无效和 147 条停止。本轮在运行前已固定双串解析器，直接对原回答解析。420 个写词位置含 28 个没有上游选题的位置，另有 3 个统计选题组格式失败，未据此排除任何评估日期。主组 60 个位置都有选题，写词时 20 个停止、40 个有效、0 个语法失败。其中 22 个提供对比短语，16 个把方向也写进对比词，去掉方向后有 5 个对象完全相同，5 个首选结果都变化。

主组 96 次付费，94 个时点取到资料，56 个时点读后保留，38 个改变概率，9 个日期至少一个种子改变分类。底层 36,773 条记录交付 959 个读数。逐项核查发现 96 次购买的最终读数都不足以支持原主题。

| 选题中的对象 | 写词阶段要求 | 实际允许读取 | 次数 |
|---|---|---|---:|
| 纽约雷达 | 十公里内强回波比例 | 地面站阵风超出持续风的幅度 | 27 |
| 纽约雷达 | 两小时回波增长 | 地面站能见度 | 18 |
| 美债收益率跳升与日经 | 新交所日经合约成交量 | 日成交量对数变化 | 43 |
| 美债收益率跳升 | 相对标普基金的超额收益 | 收盘前半小时相对标普基金的超额收益 | 8 |

纽约的扣除项使正向召回和主题召回之外的记录获选。日经的选题和写词指向不同的概念。后两种读数属于主题向量查到的候选，仍然不能说明查到美债。此处应核验两步连续性，不能把向量近邻或有购买资格当作匹配。

主组七项宏 F1 为 77.245 ± 0.726，AUROC 为 86.217。分种子为 76.932、78.075、76.727。主比较 20 项校正，区间单位为百分点。

| 对照 | 七项宏 F1 | 主组减对照 | 校正区间 | 改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|
| 固定常规背景 | 75.812 | +1.433 | −0.222 至 +3.348 | 19 / 18 | 1.000 |
| 搜前强自动及遮蔽 | 77.242 | +0.002 | −0.503 至 +0.625 | 2 / 4 | 0.688 |
| 自定日程自动 | 77.118 | +0.127 | −0.287 至 +0.596 | 1 / 2 | 1.000 |
| 同日自动 | 77.146 | +0.099 | −0.090 至 +0.464 | 0 / 1 | 1.000 |
| 同日等成本等返回量 | 77.186 | +0.059 | −0.192 至 +0.438 | 0 / 1 | 1.000 |
| 再对齐发布者 | 77.202 | +0.043 | −0.184 至 +0.403 | 0 / 0 | 1.000 |
| 只查正向词 | 77.159 | +0.086 | −0.089 至 +0.367 | 2 / 1 | 1.000 |
| 之前的数值自动 | 77.706 | −0.461 | −1.396 至 +0.473 | 8 / 13 | 0.383 |
| 原两类搜索组合 | 78.140 | −0.896 | −1.961 至 +0.090 | 6 / 15 | 0.078 |

相对隐藏历史，选题与写词的平均反馈效应分别 −0.106、+0.029。相对统计替换，生成选题与写词分别 −0.011、+0.053。校正区间均跨零。此处的比较只能解释整条程序的行为。资料身份不符时，既不能把结果记为所问事实的贡献，也不能把错配日期删掉再重算。完整记录见 `trials/twinquestions/cal`、`diagnosis/contrast/twinquestions` 和 `paired_sources/cross_report/readings/supplements/exceptions/pairs/audit.csv`。

### 按自主提问缺口补充可追溯事实

- 对应日本核心物价，按日本统计局的 [2019](https://www.stat.go.jp/info/mail/back_2019.html)、[2020](https://www.stat.go.jp/info/mail/back_2020.html)、[2021](https://www.stat.go.jp/info/mail/back_2021.html) 期号目录归档 308 份完整 PDF，解析 36 份全国月报。核对期号、标记日期、创建修改时间和报告月份，用当地标记日结束后一小时作为可用时间。取总指数、扣除生鲜、扣除生鲜和能源的同比变化，保留基期更替时各期最初印刷的数字。例如 [2020 年第 1295 号](https://www.stat.go.jp/info/mail/pdf/20201120_no1295.pdf)。不拿东京都区部、年度平均或后来修订值代替当月全国数据。现代网站上的历史 PDF 仍不能证明当年确切送达时刻。
- 对应收益率跳升，复用[美国财政部历史收益率](https://home.treasury.gov/interest-rates-data-csv-archive/)与[日本财务省国债数据](https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/index.htm)的较晚可见时间。美债取报价日 UTC 零时加两天，日债等下一交易日 UTC 一时。可查两年、十年和期限利差及一、五个已发布间隔内的变化。仅表示当时可取得的延迟日表，不能断言当日盘中突变。美国物价计划日复用预算管理办公室最初签发的年度表，按美国东部日期数到下一次计划日。它不包含事后实际发生日期。
- 对应低层水汽辐合，从原有地面站原报的温度、露点差和水平风计算。用露点推算[水汽压](https://www.weather.gov/media/owp/operations/aorc_v1_1_methods.pdf)，对风、近地面水汽压与风的乘积、水汽压各自拟合局地平面，取负散度和平流近似。至少四站且二维几何满秩。水汽压通量是代理，不能解释为实测降水或整层水汽输送。计费为所有使用的原报数。三个地区 1,130 个历史时点中各有 1,128、1,116、1,128 个同时满足条件。
- 仍要求较早两段各至少 16 个独立版本。680 个市场时点里美国、日本国债为 535、634 个不同版本。日本物价虽有 679 次可见，只有 34 个不同版本，较早两段各 7 个。美国物价安排只有四份年度版次。两者留在可查档案中，不能用来拟合方向及确认外推收益。统一处理时间范围，医疗资料较早两段也不满足这些额外来源的版本数要求。原文与收据仅存本机。运行前先准备之前的旧库和订单。

```bash
bash run.sh test_requestfacts.py
bash run.sh value_monthlymail.py --fetch
bash run.sh value_monthlymail.py
bash run.sh value_japanrelease.py
bash run.sh value_requestfacts.py
```

### 查询前声明服务和读数，再让检索器独立匹配

上一轮 96 笔费用都对应无法回答原始话题的读数。最小干预是把意图和实际找到的量分开。沿用原 1,568 条已结算训练规则，新增的 480 条单独学、按时点拼接。先看较早的配对，再看后段反馈。只有历史使用至少 12 次、在可达指定类别的场合误差收益为正、净纠错不负的条件能列为候选。原有 122 个、新增 17 个。对全部学习组使用相同的候选集，隐藏反馈组只隐藏数值，仍有这道通过信息。没有合格候选的题也保留在分母。

1. 不要求从固定新闻关键词中选。给原来的自由话题、当时返回的档案描述和这段历史支持的新列表。模型可以提出自由调查请求、停止，或声明所需的服务并拟定新主题。目录按当时具备记录的发布者及对象类别产生，服务码因任务和范围不同。模型可调查新缺口，未接入的资料本次仍按拒绝记账。
2. 写词者在该服务里预先指出所需量及方向，另写自由检索词。检索器只能看自由检索词和服务范围，不接收预定读数编号、方向、结果或样本标签。该服务的其他字段即使训练回报较差也可成为首个匹配。如果检索得到的字段与预先指定的不同，则向模型展示所需字段、原词和实际首选，允许再写一次或停止。不允许修改所需量。对照组不显示实际首选。重写仍未找到指定字段时，不读取其他字段顶替。相同输入复用模型返回。
3. 主方案用通过的提案竞争当天一次购买。费用、可用日和历史收益仍按上轮规则。另做直接按预定编号读取、第一轮匹配、同预算隐藏错误详情重写、取消范围约束、原地使用错误首选、只看初始话题、只允许旧来源等消融。切除新来源这一组仍沿用扩库后产生的问题，只测执行限制。统计选题与写词直接指定字段，不承担文本查找的失败。故生成步骤与统计替换的差值包括检索失败和主动拒绝，不能只归到措辞。再与不受生成限制的数值全库、相同时间、同一服务、相同费用和返回量、再同发布者逐一比。
4. 编号一致只能证明买到预先指定的字段。自然语言问题中的时间、具体品种、地点、变化方向仍需单独审查。若只查到一组对象的平均偏差，不宣称获得单一对象的结果。所有分组保留 1,067 个开发样本及死亡率负对照。时序尾段和原论文评估答案继续封存。

```bash
bash run.sh test_queryscope.py
bash run.sh test_queryauction.py
bash run.sh value_queryscope.py
bash run.sh value_asksource.py subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_asksource.py subject compute --physical=0
bash run.sh value_asksource.py subject finish
bash run.sh value_asksource.py phrase prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_asksource.py phrase compute --physical=0
bash run.sh value_asksource.py phrase finish
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_queryreceipt.py phrase embed --physical=0
bash run.sh value_queryreceipt.py phrase finish
bash run.sh value_queryreceipt.py repair prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_queryreceipt.py repair compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_queryreceipt.py repair embed --physical=0
bash run.sh value_queryreceipt.py repair finish
bash run.sh value_queryauction.py cal
bash run.sh value_querytrial.py cal
bash run.sh value_queryfactor.py
bash run.sh value_querytrial.py details
```

### 检查真实交付、同一天的自动对照和新问题的时间

查询分配在第一次拼接新增目录后缺字段名，停在分配和评分之前。补上名称映射，校验所有列名及原提名表版本、内容、来源和列表完全一致，复用已有模型输出。补充测试，按原清单继续，未重跑模型。选题、写词、查错分别使用 126、252、68 个不同提示，共用 446 条 9B 输出，形成 33 个策略和 9 个已有对照。按七项等权、三个训练种子，保留全部 1,067 个开发时点，日历块长 8 的配对区间另在 22 项主差值内调整。重复开发见过同一段，区间只作描述。

| 参照 | 宏 F1（%） | 完整方案减参照（百分点） | 调整后区间 | 多数票改对 / 改错 | 精确 p |
|---|---:|---:|---:|---:|---:|
| 固定常规背景 |75.812|+1.254|−0.352 至 +3.103|18 / 18|1.000|
| 原有强预测，同样也等于遮蔽新增结果 |77.242|−0.176|−0.817 至 +0.484|2 / 5|0.453|
| 自动检索全部合格项目 |77.149|−0.082|−0.704 至 +0.370|1 / 4|0.375|
| 同日自动 |77.053|+0.013|−0.419 至 +0.429|1 / 2|1.000|
| 同日、同成本、同返回量自动 |77.028|+0.038|−0.369 至 +0.459|1 / 1|1.000|
| 以前的强自动 |77.706|−0.639|−1.737 至 +0.313|9 / 15|0.308|
| 以前的两路组合 |78.140|−1.074|−2.255 至 −0.043|5 / 15|0.041|
| 完整 |77.066 ± 0.677| | | | |

| 任务 | 完整宏 F1 | 固定 | 自动 | 同交付自动 | 完整 AUROC | 完整 κ ×100 | 完整平衡准确率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 纽约 |73.984|75.100|74.526|74.073|84.04|48.24|76.96|
| 旧金山 |86.888|87.111|87.569|87.111|90.11|73.78|88.03|
| 休斯敦 |78.983|78.065|78.703|78.703|85.32|58.06|78.44|
| 标普 |46.986|38.053|47.199|46.986|66.89|30.84|48.14|
| 日经 |64.355|64.085|63.776|64.057|79.65|41.38|60.30|
| 死亡率（负对照） |89.593|89.593|89.593|89.593|97.42|79.23|89.47|
| 阳性率 |98.674|98.674|98.674|98.674|100.00|97.35|98.85|

- 三种子 77.002、77.773、76.423，平均曲线下面积 86.205%。固定背景的差距几乎全来自标普原有的强预测。302 次追加购买有 7 次没有可用返回，119 次读后保留，176 次改概率，20 次至少一个种子改类别。消耗底层 280,604 条记录，得到 2,156 条读数。同交付自动按时点匹配。遮蔽保留查询和分配，禁用新增读数，逐种子与强预测相同。
- 双因素交叉平均。展示真实结算收益给选题者 +0.074、给写词者 +0.021、交互 −0.137。与直接数值替代相比，生成主题 −0.032、生成检索词 −0.051、交互 −0.252。六项联合调整区间依次为 [−0.346,+0.569]、[−0.280,+0.284]、[−0.632,+0.307]、[−0.223,+0.159]、[−0.555,+0.254]、[−0.680,+0.018]。没有发现稳定的独立贡献。
- 主方案 60 个位置，18 个无合格选项，1 个选题格式失败，41 个选定服务。写词时 12 个停止、4 个格式失败、1 个新问题、24 个有明确目标。其中 19 个一次找到，允许修正和隐藏问题后修正都是 20 个。隐藏查错信息、指定编号和禁止新增库的主差值均为零。完全不修正反倒高 0.042。多条提案可指向同一操作，实际使用 11 种操作。语义复查保留每条原问题和全部并列提案。18 次纽约问比例增加却购买比例水平，16 次日经问上月通胀修订却交付基金成交量，5 次问最近一小时或开盘前却用交易所日表。另有一个操作对应多个问题，其中有的匹配、有的不匹配，不能按全部提案都成功统计。
- 新问题希望用美国物价发布后两年期美债收益率的跳变解释日经开盘。按[美国劳工统计局发布示例](https://www.bls.gov/news.release/archives/cpi_05122020.htm)取美国东部 8 时 30 分，按[日本交易所交易时间](https://www.jpx.co.jp/english/equities/trading/domestic/01.html)取东京当地 9 时，将预测前已有的年度计划和日本公众假日日历作近似，排除无法确认的年末年初日期。这是对自然语言问题的敏感性检查，原始预测目标依然是下一交易时段的涨跌类别。531 个有预测的拟合及校准时点中，527 个可估算，两地时钟下计划公布均晚于最近一次未来开盘。25 次计划公布落到原始任务的时段内，也不能在预测前获得公布结果。全部 531 次可查到以往发布、滞后利率变化和将来计划，但最近已公布的物价与同日报价组合只出现 25 个不同版本。日表不能识别事件的即时因果影响。此检查只读时间及收据，未读标签或重算分数。

```bash
bash run.sh test_querytimeline.py
bash run.sh value_querytimeline.py
```

### 两个来源能否合起来回答一个问题

只检查前段拟合，先不安排新的 9B 生成。把单项、简单联合、单独相乘、同时有各项和乘积这四种概率修正放到相同的已知预测上。每个查询量取当时新的记录，用早期记录换算秩和相对原先预测的偏离。只组合底层代码不相交的指标，这个约束不能保证统计独立。两项都可见才能联合使用。仍以三种子原预测平均值计算带岭惩罚的多类修正，单次每类对数变化最大 ln 2。逐步移除一个量时，保留单独可见的日期，以同一批日期的总损失比较。仅在第一段拟合，第二段设计问题，然后用此前已结算的记录重估、在更晚拟合段检查。严格去掉跨越时间切点的结果。使用已有目录，目录本身依赖两个较早分段，不能把第二段当独立证据。

| 较早段的筛选 | 组合数 | 在更晚拟合段优于相加 | 在更晚拟合段同时优于不修改、任意单项和相加 |
|---|---:|---:|---:|
| 所有满足覆盖要求的组合 | 7,174 | 3,258 | 1,014（14.13%） |
| 较早段同时过四个比较的组合 | 1,720 | 722 | 239（13.90%） |

五项中，较早占优组合的联合预测相对加法的后续平均半布里尔损失收益全为负。每项仅保留早段收益最高的一个联合问题，后段三种子平均净少对 3.33 条。组合共享大量记录，不能把计数当独立样本做显著性检验。正例任务的该目录只有一个发布来源，死亡率仍为负对照。没有用后段得失重选组合，也没有为此训练新的写词器。文件在 `requests/relations/check.csv`。

```bash
bash run.sh test_relationcheck.py
bash run.sh value_relationcheck.py
```

### 量的作用方向能否换地点或市场复现

按原预测条件下的秩偏离，与各类预测残差的内积除以带平滑的条件标准差。较早两段的方向分数求和，只把有支持的同名指标带到更晚拟合段核对。雷达项是二分类，同一指标的正负类互为相反数，仅计一次。纽约有 26 / 36 个方向维持，旧金山 22 / 34，休斯敦 3 / 36。后一项秩相关 −0.790。指标之间相关，不能当 36 个独立检验。

用同一预报截止前已成熟的历史按 16 条一批前推。共享规则为答案类别顺序、来源类别、测量名称三者完全相同。所有对象用自己的历史预测扣除可解释的部分。另查只保留同一预测提前量的影响。两边都只用各自的旧历史。不同市场可复用同批原始报告，不能当作独立信息源。跨对象系数取平均，不额外提高样本权重。每一时点每种可查指标单独回放，任务内对这些候选取平均，再汇总各任务的累计变化。包含 67,204 个可能查询，正例预测没有可共享的另一对象，死亡率不参与。数值是全目录机制诊断，未运行选题策略，尚不能代表实际付费后的 F1。

| 修正规则 | 全部提前量的累计半布里尔收益 | 净改对 | 同提前量的累计半布里尔收益 | 净改对 |
|---|---:|---:|---:|---:|
| 仅自身 |−0.641|−3.987|−0.291|−4.109|
| 仅其他对象 |−0.246|−4.133|−0.302|−3.399|
| 两者平均 |−0.182|−3.437|+0.046|−2.855|
| 一致才取平均 |−0.138|−2.786|+0.051|−2.096|
| 仅意见相反时仍照自身修正 |−0.224|−1.077|−0.268|−1.788|
| 意见相反则取消修正 |−0.417|−2.909|−0.024|−2.321|

同提前量时取消冲突可减少净损害，但连较保守的一致平均也没有优于完全保留原判断。不能单独以方向一致或者减少预期损害作为查询依据。周报较短，旧批次函数在检查本次不使用的预热段时中断。直接按相同切批函数生成后段批次，前五个完成任务逐批核对日期与摘要，未重算。见 `requests/relations/transfer`。

```bash
bash run.sh test_transferaudit.py
bash run.sh value_transferaudit.py
```

### 补充有明确地域和时效的原始分区公告

按最近一轮调查的问题，区分站点、覆盖范围和区域条件。逐期获取 [IEM 历史档案](https://mesonet.agron.iastate.edu/nws/text.php) 的整份区域预报矩阵，保存未修改的八位字节、请求参数、内容摘要和每一地区原段。地域码沿用当时的预报区，纽约曼哈顿 NYZ072、旧金山 CAZ006、休斯敦市对应当年的哈里斯县 TXZ213。尤其不能按单词 HOUSTON 直接选择 TXZ163。参考[美国气象局 2012 年的区域说明](https://www.weather.gov/media/notification/pdfs/scn12-31hgx_zone.pdf)和[后续调整](https://www.weather.gov/media/notification/pdfs/scn18-15hgx_zones.pdf)。地域范围依然可能与市界和点观测不同。

对三个发布机构使用同一套 [AFM 规范](https://www.weather.gov/media/notification/dir/AFM_Specifications.pdf)，将归档时间、报头、签发和地区行的最晚时刻另加 30 分钟。时间不一致超过两小时、错报头、重复行或无法对齐时段均拒绝。前 60 小时三小时表里的天气类型是各时刻的快照，十二小时的降水概率和累计量按结束时刻记录，不能当同一小时的概率。保存全量原文，索引只解析三小时步长的部分。缺报保留查询回执，未从邻近地区补齐。原档案不能保证真实送达时刻。第一批 14 天抽查得到 49 份休斯敦地区和 149 份纽约地区公报，旧金山返回空档。获取过程没有读取预测标签。

```bash
bash run.sh test_zonebook.py
bash run.sh test_zoneeditions.py
bash run.sh value_zonebook.py --sample
bash run.sh value_zoneeditions.py audit
bash run.sh value_zonebook.py
bash run.sh value_zoneeditions.py build
```

归档和解码按已有回执继续。可以用 `--offline` 验证本地原件，归档过程中可用 `value_zoneeditions.py arrived` 只处理已收到部分。完整归档及解码两份清单都核对后才能做全量检索。

### 对齐每份资料中的同一时间段

- 以原训练样本编号、截止、目标起止时刻联合对齐。仅凭截止检索可能把同一时刻的两个预测目标压在一起。站点和分区都读取最后一份在截止前可见的预报，限 24 小时内，保留窗口内全部三小时快照。缺一个就不计算这一项。十二小时概率及降水量范围只取整个区间都在目标窗内的部分，标出每个有效小时。降雨及阵雨、雷暴、细雨或零星小雨、冰雪天气分别记。区域数据时间规则见上，站点数据保留[点预报规范](https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf)。另保留额外延迟一小时的视图。
- 三个预报区各有 1,037 个有历史预测的时点，纽约、旧金山、休斯敦在各自目标站有完整 18 项预报量的时点为 1,032、1,037、1,037。按点区分的报告位置为 15、12、3。资料索引允许同一份报告在不同有效期上被查询，这不增加独立样本数。
- 两个市场问题都沿用已核对时间的 [11 个行业基金](https://www.sec.gov/Archives/edgar/data/1064641/000119312519019003/d685543d485bpos.htm)与相同的分钟数据，按原缓冲在截止前 20 分钟停止，取此前一小时的共同交易分钟。对收益、振幅、对数交易金额代理、相邻分钟波动、收尾表现、区间位置分别计算整段、前半、后半及后半减前半。计算前就从所有行业同时去除缺分钟。相邻分钟之间有缺口时不跨越。每个市场 680 个时点里 433 个满 60 分钟，最少有 42 个共同分钟，679 个可给出所有测量。消费必需品与可选消费可分别定位，可选消费不等于奢侈品。交易量不代表资金净流入。
- 监测周报沿用能定位到正文和版次的原始百分比。每项仅用最近三期，禁用同时刻和之后的数据。不同分母、不同病种定义各自处理，不能跨定义相减。两个周报任务分别有 182 / 191 和 216 / 231 个时点能获取至少一项，死亡率不参加学习。共同格式保留原始凭据、可用时间、区间、单位及逐读数缺失。每个资料入口只整理当时可用的事实，不按数据集给出预测。这里仅报告覆盖，不作为性能结论。

```bash
bash run.sh test_validviews.py
bash run.sh test_peerfeeds.py
bash run.sh value_validviews.py PFM
bash run.sh value_peerfeeds.py sectors
bash run.sh value_peerfeeds.py bulletin
# 完整分区档案建立后执行
bash run.sh value_validviews.py AFM
```

### 同一份外部公报中该看什么，先查无反馈的提问能否复现

候选的定义是测量和对象。单份公报内只能把单位、发布时间和有效期完全相同的记录当成同组，个体偏差用它减去其余对象的均值。若只有一份可比记录，联合读法只用公报均值。均值、只看个体、只看偏差、均值加偏差都使用相同的时间顺序、常规信息和有界更新。历史分成最早的拟合期、初次反馈、再次反馈、学习何时付费和保留原预测四段，每次只使用在新一段开始前已揭晓的答案。最后一段不进入选题反馈。站点、行业、周报分别形成 540、528、6 个可回放的候选，周报不混用不同统计口径。死亡率只保留作负对照。

9B 在没有奖惩数字时先写 60 份提问。这里的提问按任务、待核对的两个类别和三种目的组织，可跨日复用。共 12 种实际命中。另做三种倒序检查，只新增 168 次不同提示，周报只有一种对象且不重复调用。比较时固定模型、资料和参数。

- 只倒转对象顺序，两个金融任务 36/36 次均更换目标基金，其中 28 次选了新首项。天气 18 次均未变更目标站点。只倒转测量顺序，金融有 11 条右侧只写了基金代码，被预先定义的两词解析器拒绝。在原规则下可解析的 25 条中有 20 条更改了测量。日志内通用解析器的 invalid 不适合这套双字段格式，以上计数取自配套解析器及最终落点。
- 语义最近也可能找错。用基金成交额代理回答净流入，或用肺炎及流感死亡比例回答标本阳性率，均不能作为这些事件已发生的证明。把初稿及实际返回项同时展示给下一轮，可据此改问或拒绝。倒序实验只检验选题的稳定性，不产生预测精度证据。

```bash
bash run.sh test_localized.py
bash run.sh value_localized.py PFM
bash run.sh value_localized.py sectors
bash run.sh value_localized.py bulletin
bash run.sh value_inquiry.py common prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_inquiry.py common compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_inquiry.py common embed --physical=0
bash run.sh value_inquiry.py common finish
bash run.sh value_listorder.py common prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_listorder.py common compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_listorder.py common embed --physical=0
bash run.sh value_listorder.py common finish
```

### 学习什么值得查，何时采用个体相对整体的偏差

在考察这一版的校准期预测之前确定以下规则。训练期的校准数据已经被很多候选用过，留作开发和比较。末段仅落盘预测。每次实验固定基线与温度为零的 9B，生成只做一次，正逆顺序属于不同输入。三个种子来自基础预测器。这里的学习是按先后反馈改写提问和拟合行动收益，未更新语言模型参数。

1. 按问题、待核对的类别与目的置换顺序，另做一次完全相反的排列。真实组给初稿、实际返回对象和前两段回放的收益，隐藏组移除收益，错配组在同一任务同一目录内将数字循环错配，只有一项时不计错配证据。先问测量，看到实际返回的字段名后再写定位具体对象的词。允许沿用、放弃或提出目录外的问题。收益为相似历史状态加权的半 Brier 损失减少量乘 1,000，同时标出按三个种子平均的净改对数。定位对象的反馈是加入个体偏差相对读整组均值的额外收益。每个对象都使用相同规则。
2. 主要版本要求两种顺序都找到同一项才允许购买。对当前预测第一类和最需核对的另一类，只用训练后段已经揭晓的收益评估候选，计入失手与回退。每个时点至多买一项。方向和更新幅度依靠更早数据逐块学习。在最新一段出现前不看它的值。未订、未命中、未采纳均保留原预测。另设有候选必买、无候选则由自动检索代购、去掉采纳关卡和延迟一小时。对无技能的负对照从始至终不训练。
3. 同时给出不受候选限制的自动版、同日版、同日同资料库版、同日同测量版及同一实际回执只用均值或个体的对照。机会成本按付费请求及扫描上限核对，另外报告实际有效记录数。比较真实交付时，只有同日同资料库两方命中且有效记录数相同时都允许更新，其余两方都保留原预测，分母仍为所有时点。此项有交付后条件，只作机制解释。遮蔽组沿用日期、索引、发行方、所选列、可用性、记录数与计费日志，隐藏实际数值，不能据元数据改概率。
4. 把选题反馈与写词反馈组成四格，另将选题或写词替换成同样能看历史得分的数值排序，形成第二组四格。报告主效应与交互，按同一时间块同时重采样所有组，六项合并校正。直接比较的 22 项另成一组，次要比较另列。所有种子、时点和任务保留，不能按搜索成功或预期获益人工筛选。完整结论还要考虑全研究反复筛选、额外训练提示成本和旧方案，单轮区间不能消除这些因素。

```bash
bash run.sh test_feedbackplan.py
bash run.sh test_localmenu.py
bash run.sh value_localpay.py PFM
bash run.sh value_localpay.py sectors
bash run.sh value_localpay.py bulletin
bash run.sh value_revising.py common instrument prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py common instrument compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py common instrument embed --physical=0
bash run.sh value_revising.py common instrument finish
bash run.sh value_revising.py common subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py common subject compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py common subject embed --physical=0
bash run.sh value_revising.py common subject finish
# 分区下载成功并产生完整性凭据后，再执行分区和联合部分
bash run.sh value_zoneeditions.py build
bash run.sh value_validviews.py AFM
bash run.sh value_localized.py AFM
bash run.sh value_localpay.py AFM
bash run.sh value_inquiry.py expanded prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_inquiry.py expanded compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_inquiry.py expanded embed --physical=0
bash run.sh value_inquiry.py expanded finish
bash run.sh value_listorder.py expanded prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_listorder.py expanded compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_listorder.py expanded embed --physical=0
bash run.sh value_listorder.py expanded finish
bash run.sh value_revising.py expanded instrument prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py expanded instrument compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py expanded instrument embed --physical=0
bash run.sh value_revising.py expanded instrument finish
bash run.sh value_revising.py expanded subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py expanded subject compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_revising.py expanded subject embed --physical=0
bash run.sh value_revising.py expanded subject finish
# 追加的消融也要在第一次联合预约和评分前完成
bash run.sh test_unanchored.py
bash run.sh value_unanchored.py common instrument prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py common instrument compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py common instrument embed --physical=0
bash run.sh value_unanchored.py common instrument finish
bash run.sh value_unanchored.py common subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py common subject compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py common subject embed --physical=0
bash run.sh value_unanchored.py common subject finish
bash run.sh value_unanchored.py expanded instrument prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py expanded instrument compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py expanded instrument embed --physical=0
bash run.sh value_unanchored.py expanded instrument finish
bash run.sh value_unanchored.py expanded subject prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py expanded subject compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_unanchored.py expanded subject embed --physical=0
bash run.sh value_unanchored.py expanded subject finish
bash run.sh value_localmenu.py menu
bash run.sh value_localtrial.py cal
bash run.sh value_localtrial.py review
bash run.sh value_localtrial.py factor
bash run.sh value_localtrial.py details
```

站点、行业和已核对口径的周报这一批，选题 360 条独立提示，写词 586 条请求去重为 418 条。真实反馈 120 次选题看到 52 次 NEW，其中 36 次出现了已有字段的完整名称，12 次要求的是流感阳性率。沿用原命令语义，NEW 暂不作为命中。正反两个顺序下找到同一测量的有 20/60 个规划问题，最终定位同一对象的为 13/60。隐藏两步反馈时分别为 44/60、34/60。它们是可覆盖性诊断，不是成功率或 F1。在读校准期效果之前另检查能否不改写原回答，按目录核对 NEW 命令，防止将命令格式与实质检索能力混淆。

### 封存联合预测前增加的两个误差来源检查

原始选题的金融问题中，真实反馈组有 71/72 次在修订测量时提到初稿同一代码。为免前次选择直接限制本次选择，追加一组仅遮住第一次提问和当时返回项中的对象名称。两步都保留实际历史数字、原测量、资料说明、排序和开放搜索。第二步能看到本次改写的完整新问题，包括其中新主动写下的名称。只有一个可选对象时，目录也可能泄露身份。本操作检验初稿影响，不保证去除所有身份信息。

另一处理保留每一条 NEW 原回答。仅当测量名与原字段、对象名或其原代码完整且唯一对应，只夹有语法连接词时才允许在本地找到候选。仍需写词和经过同样的拒绝机制。还有额外地点、条件或矛盾字段时不做近义补全。训练开始时的 52 条真实反馈 NEW，36 条包含已有字段名，只有 31 条能通过完整匹配（行业 23，站点 8）。不能把这些算作发现了新新闻。

改动在任何联合预测或校准评分前确定。保留原来的主方法和全部比较，扩充为 73 个策略加历史对照，47 项直接比较统一校正，另有 34 项次要比较。除原两张四格表外，增加遮名加核对目录条件下的两张表，以及遮名、核对两个因素的四格。最后一张表中 topic 为遮名效应，language 为目录核对效应。共 15 个四格对比统一校正。所有方法使用同日同一强基线，完整与对照的订单先统一封存，只计算已获订阅的记录。技术层面，打标签的探索轨迹来自训练期，保存查询的原文和解析状态，实时读者只能访问已订阅的同档案测量。

### 从模型没有找到的临床阳性率追到周报附表

两个早段中模型能在目录看到死亡比例，但外部请求中多次点名流感标本阳性率、周末日期和过去四周均值。早期 71 篇有关周报里，37 篇未从正文取到这一指标，均是有图表链接的 HTML 报告。顺着[原周报](https://www.cdc.gov/flu/weekly/weeklyarchives2016-2017/Week26.htm)定位到[同一版的临床实验室附表](https://www.cdc.gov/flu/weekly/weeklyarchives2016-2017/data/whoAllregt_cl26.html)。链接发现、解析器和时钟审核有人参与。这个过程不能表述为模型独立完成互联网检索。

- 按[疾控中心的周次规则](https://stacks.cdc.gov/view/cdc/22305/cdc_22305_DS1.pdf)核对跨年。只取临床实验室、匹配的流行季、周编号和七列标题，日期与计数要自洽。表格有时乱序，例如 2017 年第 36 周最前两行是第 35、36 周，最后一行为第 34 周。必须校验全套周次，先按编号定位，不能按行尾取值。原图表中的百分比按发布值存储，逐项用分子和总检测数审查，舍入差异容许 0.02 个百分点。
- 只按独立附表自己的 Last-Modified 时间加 36 小时使用，保留再延迟一小时的对照。拒绝过早或过晚的修订、未知时间和超出保鲜期的记录。这种时间戳不是实际首次上线时间的独立证明。后来的同周数字不能提前用于上一期。四周等权平均与按样本数汇总分开，所需周次不全则缺失。
- 在原阳性率训练时钟与前置历史范围内查 248 个版次，220 个通过，28 个返回 404。5,563 条行记录含滚动重复与修订，不能当作独立样本。原有的三份历史正文口径在 231 个时点中可覆盖 124 个，附表口径覆盖 215 个，其中 200 个可算完整四周均值，207 个可以比较上期修订。按不同版本数，最早两个时段当前周阳性率由 15、9 变为 17、36。旧口径要求三份有效周报，新口径一张表能含多周，因此仅作可获取性诊断。新增数据不改写已经训练的前一轮，后续所有对照都可以使用。
- 同期分区档案完成 225 个分段，纽约 10,599 份、休斯敦 4,286 份、旧金山 0 份。后者只说明本入口未返回该产品，仍有独立站点公报。纽约 34 个分区、休斯敦 23 个分区，原 1,037 个时点分别有 1,036、1,037 个能获得完整目标窗口的预报。解档与标记已逐批校验，续跑沿用已有成果。

```bash
bash run.sh test_clinicissues.py
bash run.sh test_clinicviews.py
bash run.sh value_clinicarchive.py
bash run.sh value_clinicissues.py
bash run.sh value_clinicviews.py
```

### 核对购入的对象，再补交旧问题

最初联合生成组有候选的 656 个校准时点都被历史价值规则拒绝，宏 F1 77.2424%，完全回到严格基线。隐藏初次对象并核对原文的版本有 149 个付费时点，全部是休斯敦任务。逐笔检查发现文本明确指定 TXZ163，即同名的休斯敦县。城市所在的哈里斯县当期为 TXZ213。可参考 [美国国家气象局原区划](https://www.weather.gov/media/notification/pdfs/scn12-31hgx_zone.pdf) 和 [后续变更](https://www.weather.gov/media/notification/pdfs/scn18-15hgx_zones.pdf)。这些记录只能按可能的参照地解释，不能当作找到目标城市。仅一个种子的一个分类改变，多数票没有改变。

- 1,067 个训练期校准时点，七项等权，三种子均值与样本标准差。隐藏初次对象并核对原文的结果为 77.2222 ± 0.754。同期常规背景 75.8116 ± 0.959，严格基线 77.2424 ± 0.788，自动同时读个体和总体 77.2694 ± 0.352，自动只用报告均值 78.0840 ± 0.516。最后一种自动法付费 873 次，869 次有效。不能把与常规背景相差的 1.411 个百分点归给本次生成。
- 以八时点主块、20,000 次配对重采样为准。相对同日同库自动的 77.1709%，差值 +0.051 个百分点，47 项内同时区间 [−0.169, +0.361]。多数票改对 2、改错 0，精确配对检验 p=0.50。相对直接用均值的自动法为 −0.862 个百分点，次要比较区间 [−2.264, +0.417]，改对 6、改错 9，p=0.607。
- 五张四格表合并校正。上述版本相对数值排序，生成选题和生成定位词的平均效应为 +0.233 [−0.450, +0.972]、−0.324 [−1.402, +0.805] 个百分点。相对隐藏反馈，给选题和写词看历史收益的平均效应为 −0.076 [−0.204, 0]、+0.030 [0, +0.112]。未证实独立改善。这里包括未付款、失败和未采纳。该轮 2,288 条不同新提示的结果供多个方法共用。校准期 81 组，末段 78 组只封存预测，三个额外历史对照只有校准期。
- 原行业库增加 16 种标普现货指数读数。两个市场各 680 个时点，逐分钟校验重叠的 11 个行业没有损失或改写。原有数据、补充的流感附表都按原三段反馈规则处理。行业基金与指数是不同标的。阳性率数据须区分临床实验室与死亡登记。
- 对原 260 条未解检索任务调换新增目录的正逆顺序，共用 124 条不同提示。95 条两种回复一致，但可见错误地用指数代行业或用临床实验室代死亡统计机构。要求原提问与新增目录各自换序都成立，按主方案只剩两个阳性率提问状态，覆盖 51 个校准时点。历史价值不足，0 次自主追加。即使强制请求，51 次均返回，也全被采纳规则拒绝。原先有订单的时点不再追加。
- 补交组和补交前逐点一致。开放额外资料给自动法，按均值的强自动变成 892 次查询，宏 F1 仍为 78.0840%，曲线下面积从 86.3970% 到 86.4006%。自主相对这一组为 −0.862 个百分点，同轮区间 [−2.167, +0.330]。校准时点已反复用于开发，只说明本轮未找到改善。禁止据此反调阈值后宣布验证成功。log 中的 selected 对合成方法仅指最后一个增量，绝对查询和采用量需读对应的逐阶段日志。

第一次生成订单时对扩充后的策略表处理不全，已修正并补测。旧提示和推理结果全部沿用。

```bash
bash run.sh test_proposallists.py
bash run.sh test_comparables.py
bash run.sh test_deliverytrial.py
bash run.sh value_comparables.py
bash run.sh value_supplements.py
bash run.sh value_redelivery.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_redelivery.py compute --physical=0
bash run.sh value_redelivery.py finish
bash run.sh value_deliverytrial.py cal
bash run.sh value_deliverytrial.py review
bash run.sh value_deliverytrial.py compare
```

### 自动读完整报告以后，旧的自主检索还有多少增量

事先锁定一种已有的无参数合并规则。所有新组都获得同一份扩库后按历史收益自动选择测量、读取同期报告均值的预测。另一路使用此前已经冻结的检索结果。相对同一无新增报告的基线，同向的对数概率增量只保留更大者，反向相抵。不改任何时点、领域、权重或订阅条件。两路可用到相同的原档案，不能假定独立。新实验没有重新发起检索或模型调用。

主要对照是两边实际交付记录量一致的版本。比较完整自主和完整自动，以及自动查正文配自主查指标、自主查正文配自动查指标。另报原预算下允许返回数量不同的比较、独立安排预算的自动法、共同底座、固定常规背景和去掉新增均值。两套自动都必须考虑。按各阶段之和计费，重复的请求照计。事后截齐返回数量仅供归因。这里估计的是两条完整策略的条件增量，包含读法，不能直接当成生成词本身的收益。

### 共同自动预测下的结果

共用的报告均值组在 1,067 个校准时点请求 892 次，4 次缺失，859 次改变概率。每条组合策略对这份报告另计费。等交付的主对照双方总请求都是 1,804 次，前两轮各返回 121 篇材料与 2,131 条讨论，方向问题读取相同的 20,960 个值，共同报告再返回 16,598 个读数。独立安排检索的自动对照共请求 1,855 次。费用是查档次数，未计离线训练与提示生成，不能等同计算耗时。共用的报告是外部数据。

|检索策略|七项宏 F1 %|与该组比较的自主差值，百分点|15 项校正的 95% 区间|改对 / 改错|精确 p|
|---|---:|---:|---:|---:|---:|
|等返回量自主|78.564 ± 0.220|基准行| | | |
|固定常规背景|75.812|+2.753|+0.566 至 +5.167|29 / 16|0.072|
|先前严格自动|77.242|+1.322|−0.013 至 +2.762|15 / 5|0.041|
|仅共同报告|78.084|+0.480|−0.145 至 +1.227|8 / 1|0.039|
|等返回量自动|77.980 ± 0.107|+0.585|−0.137 至 +1.409|8 / 2|0.109|
|自主查正文，自动查最后一项|78.510|+0.055|−0.376 至 +0.467|3 / 2|1|
|自动查正文，自主查最后一项|78.033|+0.531|−0.096 至 +1.319|6 / 1|0.125|
|独立自动|78.032|+0.532|−0.152 至 +1.301|9 / 2|0.065|

按相同请求数保留自然返回量时，自主为 78.679 ± 0.281，自动 77.943 ± 0.077。差值 +0.736 [−0.008, +1.584]。两个对照的三种子都同向。固定自主的正文与判读，只把最后一轮反馈隐去为 78.686，最后一次追问整体去掉也为 78.686。不能说反复检索有效。两类策略的逐项分数、曲线下面积、κ、平衡准确率和灵敏度区间见 trials/strongbed/cal 及 diagnosis/contrast/strongbed。

在相同交付下，沿用原 64 个调换材料和判读的组合逐一接入共同报告，诊断结果见 diagnosis/increment_after_mean。跨调换顺序平均后，选文 +0.191、选段 −0.003、两次判读合起来 +0.329、最后一轮 +0.069。最后一轮沿既有路径再细分为选题 −0.080、词 +0.069、方向 +0.080。区间均包含零。只固定其他环节为自主版本替换材料时，差异仅为 +0.066，改对 1、改错 0。文档的平均贡献集中在标普任务，不能将总差异或读法收益都归给检索。全程没有读取末段或原测试标签。

```bash
bash run.sh value_strongbed.py cal
bash run.sh value_strongbed.py review
bash run.sh value_strongbed.py compare
bash run.sh value_strongbed.py secondary
bash run.sh value_aftermean.py
```

### 查证对照对象能否带来整体报告之外的信息

本轮检验同一发布者、同一量、同一时段下的两条记录之差。常规信息和公开报告均值共同保留。只改变检索的内容或信息反馈，读数统一。先冻结此处的训练过程。各方都能不下单，或在得到返回后维持原预测。

1. 沿用原切分和有技能判定。最早历史供初次读数训练。第二段按当时的基础预测核对实际得失，得到初步经验。后续每个块使用此前成熟记录的历史收益给可用报告均值报价，再按方向与过去实际收益学习采纳幅度。最早没有这些历史价格时沿用原始预测。训练用的自动订阅是早期近似，最终比较统一直接复用更完整的扩库自动均值版本，校准和历史末段不重新计算旧预测。
2. 每次只问一个共同量的两条有名称的记录。跨对象必须具有相同的有效掩码、可用时刻及指标。只有一个对象的历史序列，必须有另外一个早于当前可用版本的不同发布时刻。新增指数的同业只用于与指数比较，行业间报价仍沿用旧库。缺失任一个量就不修正。术语查询与读数的顺序分开，数值差的方向由相同的历史阅读器学习。任何主体或任务都不能获得手工指定的系数。
3. 两个早段的反馈先估计不提问相对收益，再与同一来源下的自动搜索比较。第一段没有更早的提问收益记录，由不搜担任参照。第二段自动法可用第一段的收益估计。问什么必须在第三段结果出现之前确定。第三段只用于历史报价。下一阶段所有收益、方向、购买与保留选择只使用更早时点。任何训练期排名都不能直接当作已获得的提升。历史末段只产生预测。

```bash
bash run.sh test_comparisonguards.py
bash run.sh value_contrastbase.py
bash run.sh value_duelledger.py PFM
bash run.sh value_duelledger.py sectors
bash run.sh value_duelledger.py clinical
bash run.sh value_duelledger.py bulletin
bash run.sh value_duelledger.py benchmarks
bash run.sh value_duelledger.py AFM
bash run.sh value_duelledger.py close
```

### 让模型学会改问，并自行确定参照对象

共 20,790 个历史可训练的两条记录组合。对照编号按真实档案记录生成。不把它们当成独立样本。按目标任务的当前预测及最有可能的另一个类别形成问题，有三种提问角度。先训练整个提问库再按预测状态调用，9B 不会看到这个时点买回来的数值后才决定是否购买。

- 第一次 60 个草稿中有 33 次停止，22 次标 NEW，5 次直接进入语义查找。标 NEW 的结果存在完整已知标题，所以复用原始回答，在检索反馈中展示唯一连续完整的标题。标题作为候选，不能把匹配到标题当成实际命中。第一次提示预检时已将 S&P 500 US cash stock index 的全称与题目中的 S&P 500 US stock index 对齐，同时禁止把行业基金、日经指数或同名邻县当成目标。预检时未产生模型回答。
- 训练时按初次草稿返回的内容修订提问。相似预测下的平均半布里尔收益减去同期保留原预测与自动搜索中较好的平均收益，按 1,000 倍显示，数值越高越好。第一段没有早期搜索业绩，可与不搜索比。第二段有用第一段业绩定价的自动搜索。这里的自动对照按资料库分别计算。先看同度量内所有可比组合的均值决定查什么。随后写词时只能看到实际返回的标题及其中每个对象在不同配对下的平均收益，不能偷看最优配对。为减少同名错误，接受的两个主体各自必须含实际名称或代码及属性，参照地点、行业基金不得自称目标。其他不清楚的条目保留未解决状态。这个查找动作有实名要求，保留开放的选题词并记录落在库外的问题。
- 预先规定主组为两步都看真实反馈。分别与完全相同常规预测、不再追加检索、不限提问的强自动、相同日期自动、同日同档案自动、同日同度量自动、遮蔽、强制查、强制用和原草案比较。另查延迟、未找到、角色缺失和交付不等。所有组保留全样本，遮蔽保留时间、主体、来源、命中、元数据及计费，不能使用数值或其衍生分数。
- 两组四格表分开检验给模型看历史得失与让模型代替数值排序。第三组按同一天同一资料库同时拿到两项才能用，未满足条件的两边都回退，只用于解释。提示重复只算一次。无论谁选，读法、上限和后验回退完全相同。评分、查询和报告口径固定后在本轮探索性校准期比较，不对原验证或原论文测试评分。

原定付款决策与选题绑定时，在真实、遮蔽、错配反馈下分别有 59、54、56 个位置停止。真实组唯一非停止的提问指向实验室阳性率。写出的两个对象是指标标题与同一实验室，无法分辨两个版次。该组没有可付款的对象对。保留原结果，追加训练提案阶段与真实消费分开的对照，仍按原规则定价和采纳。两次提问的共同生成结果复用。第二轮仅更改提出选题的要求，不重新计算已有的数值排序和草稿对照。临床实验室和行业指数错配需要分别保留。按通用检索输出格式解析时含竖线的双查询会标为 invalid，独立核算以双记录协议对未改动的原输出复核后的状态为准。语义错配与输出格式失败应分别报告。

```bash
bash run.sh test_pairedterms.py
bash run.sh value_pairbrief.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairbrief.py compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairbrief.py embed --physical=0
bash run.sh value_pairbrief.py finish
bash run.sh value_pairlessonsseq.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairlessonsseq.py compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairlessonsseq.py embed --physical=0
bash run.sh value_pairlessonsseq.py finish
bash run.sh value_pairedterms.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairedterms.py compute --physical=0
bash run.sh value_pairedterms.py finish
bash run.sh value_nominatebefore.py proposal prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_nominatebefore.py proposal compute --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_nominatebefore.py proposal embed --physical=0
bash run.sh value_nominatebefore.py proposal finish
bash run.sh value_nominatebefore.py writer prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_nominatebefore.py writer compute --physical=0
bash run.sh value_nominatebefore.py writer finish
```

### 同一份报告内，选两条记录有用吗

冻结的 realcomparison 以完整自动报告为起点，原先的自动、固定常规和此前联合检索均保留。先冻结全部订单，再读值，再冻结预测。只对原训练期反复使用的 1,067 个校准时点评分，1,071 个末段时点只生成预测。20,790 对候选依历史条件收益排序时，极易受多次尝试影响。各组都能放弃搜索和保留原预测。把允许训练时探索、正式下单时再放弃和入口格式修复放在独立对照中。六批 9B 去重后实际新增 60、180、92、180、135、51 条生成。推理的随机种子不用于估计标准差。

训练时不要求立刻付费并反馈真实历史误差的 60 个问题中，21 个未取得主题，32 个提出可区分的两条记录，余下 7 个停止或未通过双查询协议。跨组送去修复的 139 个位置中，4 个修复、87 个停止、32 个格式失败、14 个缺对象、2 个未识别。主组没有因此增加订单。60 个位置的不同语境共选出 19 对不同记录。最后一段训练记录结算后，其中只有 3 对在校准期某个预测状态中有正估值，只有 2 对在被提议的语境实际成交。826 个时点有可匹配问题，实际 163 次都在休斯敦。147 次比较得州两个不同地区 12 小时降水量上界，16 次比较两个站点的降水时段比例。Houston County 仅作异地参照，不能当成休斯敦市。

|策略|额外请求|两值齐全|修正概率|至少一种子改变类别|七项宏 F1 %|自主减该行，百分点|时间块 95% 区间|
|---|---:|---:|---:|---:|---:|---:|---:|
|训练时先提案，按收益下单，修复无效对象|163|163|42|2|78.039 ± 0.479|参照| |
|不追加搜索|0|0|0|0|78.084 ± 0.516|−0.045|−0.112 至 0|
|同订单遮蔽两个数值|163|163|0|0|78.084|−0.045|−0.112 至 0|
|同日自动|163|163|63|7|77.964|+0.075|−0.222 至 +0.392|
|同日同来源自动|163|163|68|9|77.933|+0.106|−0.165 至 +0.428|
|同日同指标自动|163|163|148|5|77.983|+0.056|−0.068 至 +0.215|
|有提案必查|826|824|365|7|77.814| | |
|独立全目录自动|1,025|1,022|878|71|76.296|+1.743|+0.415 至 +3.100|

表中追加请求不包含共同报告的 892 次查询。遮蔽保留时点、对象、来源、指标、费用、覆盖与发表时刻，隐藏两条读数，逐项核对原概率与分类完全恢复。主组 121 次查到后保留原预测，904 次未查。相对不追加搜索，三种子差为 −0.075、−0.060、0.000，多数票无改对或改错。相对同日自动，多数票改对 3、改错 2，精确 p=1。主组曲线下面积 86.389%，低于不追加的 86.401%。相对固定常规宏 F1 高 2.227，相对原严格自动高 0.796，这两个差值包含共同报告的贡献。相对等返回量的旧联合检索低 0.526。全目录自动在大量候选里择优后表现差，不能只用它证明自主搜索有效。

两个独立的四格消融如下。生成选题相对数值排序平均 +0.076，生成双查询相对数值排序 +0.047，交互 +0.257。向选题和写词提供历史反馈分别 +0.044 和 −0.036。21 项校正后上述区间全部含零，58 项直接比较中自主相对同日自动的校正区间为 [−0.468,+0.655]。当前这轮不足以支持额外查两条记录。诊断文件在 trials/realcomparison/cal 和 diagnosis/contrast/realcomparison。全部为训练期探索。首轮评分前更正了延迟组名称与阶段前缀的冲突，沿用原订单和推理。单元测试 1,204 项通过。

```bash
bash run.sh test_duelschedule.py
bash run.sh value_pairrepair.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_pairrepair.py compute --physical=0
bash run.sh value_pairrepair.py finish
bash run.sh value_duelorders.py cal
bash run.sh value_duelorders.py review
bash run.sh value_dueltrial.py cal
bash run.sh value_dueltrial.py review
bash run.sh value_dueltrial.py factor
bash run.sh value_dueltrial.py details
```

### 按播出时刻和档案可用时刻分别提问

检查新候选目录时，2019–2022 年四个 Drinkall 财经文件与 captured_news 对应历史文件逐字节相同，新增 0 篇，不采用新的导入结果。另一个[新闻抓取集](https://www.kaggle.com/datasets/jonasbecker98/news-website-articles)抽样包含 2018 年刊发、2021 年才抓取的内容，也不回填到刊发日。

新接入 [GDELT 与 Internet Archive 的电视字幕词频表](https://blog.gdeltproject.org/announcing-the-television-news-ngram-datasets-tv-ngram/)，利用每个频道、每个 UTC 半小时内的单词计数。第一批为 [KGO](https://data.gdeltproject.org/gdeltv3/iatv/ngrams/FILELIST-KGO.TXT)，旧金山 ABC 成员台，既有本地也有全美报道。一个词不能证明当地事件发生，表中也没有可供还原的完整语句。不能把它当成本地新闻全文。各任务可查同一公共来源，不能将旧金山台自动视为纽约或休斯敦当地新闻。跨地区必须检验其适用范围。

- 训练期有预测的时点，对齐三个不同的 24 小时窗口。主档案时钟 indexed 采用发布者给出的最长 72 小时索引缓冲，再要求整天 UTC 档案均已过缓冲。对照 aired 是自带字幕记录器、在每个完整半小时后等待 15 分钟的模拟，slow 等待 24 小时。所有时钟严格早于预测。同一天多个窗口只下载一次，共需核实 2,619 个 UTC 日期。早期节目来自事后整理，不能主张 2012 年即可在线调用 2019 年才推出的服务，也不能保证每份历史文件在假定时间已经上线。
- 许可范围内按站、日和文件散列登记。缺档与有档无该词分别记，半小时内重复统计同一词时该块放弃。中断按已确认文件续传。两个传输通道不同时下载。原始记录只存本地。分析词不区分大小写，仅统计从英文字母开头的字母数字串，复用原文和讨论索引里的词法。全局存储地址不用于频率和排序。
- 另用每项原已准入的公告版本，按预测样本编号与发表渠道重建正文及标题索引。回溯长度为该预测窗口长度与一天中的较大者。共 14,370 个样本和渠道组合、86,251 篇次，包括同日跨任务重复使用。讨论取最近一天，按可用时间与稳定编号校验，529 个不同截止有 2,419,691 条次。用搜索计数时必须披露扫描范围、实际命中以及退回原预测次数，不把离线统计当成单篇查询成本。

```bash
bash run.sh test_airedwords.py
bash run.sh value_broadcastfile.py KGO
bash run.sh value_wordwire.py editions
bash run.sh value_wordwire.py discussion_posts
bash run.sh value_airedwords.py KGO
```

### 让模型在较早一段历史中检查自己想问的新闻

按相同历史和当前预测分开提问。生成只在训练时执行，应用时按当前首选类别、竞争类别和历史价值选已学查询，并保留不查的选项。这不代表每个时点都重新生成词，或模型能凭词频自行证实报道。

- 有效的六个任务，按类别的每个有序对分别寻找直接前兆、间接原因和误报条件。60 个初稿位置，先自由提出一个主题，再写检索词。最初固定四个不同英文词。29 个停止、6 个主题因含数字被拒、25 个写词，12 个词组符合严格格式。保留严格组。另以相同主题放行指数名称与阈值中的数字，继续禁止年份。仅对 6 条新放行的主题执行之前没有的写词，复用其余结果。对原始输出取 1–6 个不重复检索词，24 条有效、5 条合并重复或连接词、2 条格式失败。另 29 条没有主题。
- 原拟合期按结束时间隔离成四段。前两段形成经验，后两段顺序检验修改后的查询与决定要不要采纳。三项天气每项分别为 173、175、116、117。两项金融各 113、114、76、77。阳性率为 36、38、25、26。此处的分段不是重分测试集。边界未结算行不能当作更早的反馈，死亡率一项继续作负对照。
- 只从第一段确定每个渠道有历史支持的常见词，并按对原预测两类残差差的关联及前后稳定性排序。语义对照用本地 Qwen3-Embedding-0.6B，按题意和待验证方向检索相同词表。对任一主题还可以用早期同现和收益扩词。模型自行写出的词没有这个词表限制。初稿每个问题在第二段与不查、同词数的统计、语义和扩词策略逐一比较。每个真实词表返回各个时点和各个机构的实际提及频次，除以同一来源同期的可检索词数。先扣除原预测和篇幅可以解释的部分。未覆盖和覆盖但零次提及分别登记。完全没有命中时保留原概率。
- 给第二轮选题和写词者的结果包括命中日期数、相对保持原预测的半布里尔损失节省和净改对数。分别隐藏、取反或给出第二段的真实得失。隐藏时仍见词表、覆盖和早期统计候选，因而这衡量给出已结算得失的增量。另对照纯数值、只用语义、同一选题用统计扩词。这里固定搜索引擎、词频读者的训练算法、原有第一自动预测和 9B 解码参数。四格消融沿用同一批样本。此轮仍是训练期的候选研究。全套回归测试 1,215 项通过。

```bash
bash run.sh test_clippingdesk.py
bash run.sh value_clippingask.py idea prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clippingask.py idea compute --physical=0
bash run.sh value_clippingask.py idea finish
bash run.sh value_clippingask.py words prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clippingask.py words compute --physical=0
bash run.sh value_clippingask.py words finish
bash run.sh value_clippingseed.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clippingseed.py compute --physical=0
bash run.sh value_clippingseed.py finish
bash run.sh value_clippingdesk.py
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clippingstudy.py embed --physical=0
bash run.sh value_clippingstudy.py fit
bash run.sh value_clippingedit.py idea prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clippingedit.py idea compute --physical=0
bash run.sh value_clippingedit.py idea finish
bash run.sh value_clippingedit.py words prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clippingedit.py words compute --physical=0
bash run.sh value_clippingedit.py words finish
```


### 固定检索预算后核对每次修订的作用

KGO 目录 2,619 个所需 UTC 日有 2,613 个归档，缺 2019-12-22、2019-12-23、2020-05-01、2021-03-28、2021-06-19 和 2021-06-20。每个时钟 1,987 个不同截止，三种时钟共 5,961 行；重叠的时间窗不能算成三份独立资料。公开词频口径包括非新闻内容，不能确认某次提及指哪篇报道。

- 真实反馈后，22 个初稿主题照用，14 个在原本无主题时要求 KEEP（程序记无效），11 个明确停止，13 个重新写了主题。按忽略大小写后对比，有 2 个复述、6 个改写、5 个新提。隐藏反馈仅 1 个改写、3 个新提。反向反馈有 4 个改写、12 个新提。改写量本身不要求单调。初稿与修订使用的基础预测不变。允许查询词数不同的方案统计全流程收益，要求严格等词数的方案估计条件差异。
- 同一个读者按发布方计算词的相对频次，按更早发布的资料换算为经验分位，控制当时的原概率和每个来源可查询的总词量。用多项逻辑模型的一步更新估计每类的残差，各类对数概率的修正绝对值不超过 ln(2)，岭惩罚 8。第一、二段只用于早期拟合和提问反馈。修订后的提问在第三段上学习朝不同方向修正时应保留的份额。第四段按第三段冻结的采纳规则计算实际收益。购买和保持都按训练期历史决定。最后四段的已结算训练记录允许重新估计连续系数，不能用校准或末段答案。
- 每个候选有三个问题位置，仅对当前首选和竞争类别匹配的位置估价。独立自动可以在每个位置取语义或统计的方案并且不查。严格配对自动按自主的日期、问题位置和一个至六个词的确切长度，比较相应的语义和统计备选，有相同的采纳后处理。另允许自动组在相同限额下不搜。共同命中对照让两侧都回退到相同背景，除非双方都找到提及。遮蔽响应保留订购、覆盖、命中、扫描量和可用时间，屏蔽读数到概率的全部通路。另设标题替换，在拿掉公告正文时保留原外部频数的分母，因此该组仍有篇幅信息。
- 两类四格分别比较“主题、写词给不给反馈”和“主题由谁提、查询由谁写”。在第二组，机械主题为已评分的候选词集，机械写词为依据早期词的同现与收益扩展。另用自主已经下单的位置，只保留四组都有查询的情形，截到四组最短词数，其余时点四个都退回。以此衡量相同机会下的作用，同时披露全体策略结果。匹配位置由自主的计划决定，不代表自动会如此调度。四格内的交互项不与两个主效应重复相加。主比较 36 项，次要 17 项，四格 12 项分别校正。保留逐任务、每个时段长度及全部多数票翻转记录。

在反复使用的训练期校准 1,067 例上，七项等权宏 F1（%）如下。前一层自动对照保留。下表的搜索仅统计在该层之上追加的检索，不把不同层的成本相加后再比较。

|策略|宏 F1|AUROC|追加次数|改变概率的时点|至少一个种子改变分类|
|---|---:|---:|---:|---:|---:|
|固定常规|75.812|85.493|—|—|—|
|已有自动检索|77.242|86.229|—|—|—|
|保留前一层强自动预测|78.084|86.401|0|0|0|
|此前的组合方案 policy|78.564|86.500|—|—|—|
|自主选题和写词|77.921|86.356|74|44|5|
|同日同位置等词数自动|77.924|86.356|74|36|6|
|同日同位置等词数语义检索|78.172|86.391|74|20|1|
|自动独立定时和选词|77.805|86.461|582|264|15|
|强制有词就检索|77.378|86.306|958|527|28|
|遮蔽返回值|78.084|86.401|74|0|0|

- 自主在日经执行 46 次，流感阳性率 28 次，其余任务没有追加检索。与等词数自动各用 252 词、239,334 个可检索单元，包括 1,816 个电视半小时、3,445 篇次和其余讨论条次。按至少一个词命中计，自主有 9,843 次提及，自动 19,513 次，双方 74 个时点都命中。自主另有 993 个时点未订购，30 个已订购且未改变概率。自动相应为 993 和 38。共同交付没有改变配对结果。遮蔽与保持原预测逐元素相等。全部时点计入。
- 自主三个种子宏 F1 为 77.976、78.476、77.312，均值 77.921 ± 0.584。等词数自动为 77.924 ± 0.429。按时间块 8 的配对 95% 区间，自主减等词数自动 −0.002 个百分点 [−0.324, +0.311]，多重校正 [−0.538, +0.512]，多数票改对 0、改错 1，精确 p=1。块 4 和 16 的区间也跨零。相对前一层强自动 −0.163 [−0.342, −0.026]，校正后 [−0.488, 0]，三个种子多数票没有改变。相对固定常规 +2.110 [+0.626, +3.670]，校正后 [−0.173, +4.771]，不能把整条链的差值归给末次搜索。
- 与强制搜索相比，允许不搜索 +0.544 [+0.212, +0.918]，本轮次要比较校正后 [+0.077, +1.137]，改对 10、改错 0，p=0.00195。两侧均允许拿到材料后保持原预测。说明在本轮校准中应保留不买的选择。相对独立自动 +0.116 [−0.238, +0.447]，相对等词数语义自动 −0.250 [−0.492, −0.061]。去电视 77.961、去讨论 77.909、去公告 77.912、以标题替代正文 77.668。提前到模拟播出后或等待一天，分别为 77.914 和 77.839。
- 四格平均效应以百分点计。是否让模型看到早期收益，选题 −0.040、写词 +0.197，校正后分别 [−0.224, +0.044]、[−0.014, +0.549]。严格在四组共同可执行的位置和长度上比较，64 次、212 词，两个效应都是 0。是否由模型生成，选题 +0.116、写词 +0.017。严格对齐后 74 次、232 词，选题 +0.042 [−0.120, +0.219]、写词 −0.062 [−0.159, +0.005]。没有证据支持生成或反馈独立改善了分类。
- 冻结过程发现空订单分支的数组形状不一致，改为和非空路径相同的二维形状并补测试。原始回答、订单和训练结果未重算。1,221 项回归测试通过。截止该轮有 200 份校准汇总及 12,047 行策略汇总（含复用对照），报告的校正只对本轮事先定义的组内比较有效。后段 1,071 条只保存预测，未拿来选方案。没有打开原测试答案。下一步复用问题和订单，用 CNN 做同一时段、另一渠道的替换，同时核查任意词命中究竟覆盖了多少完整问题。

```bash
bash run.sh test_clippingtrial.py
bash run.sh value_clippingtrade.py fit
bash run.sh value_clippingtrade.py cal
bash run.sh value_clippingtrade.py review
bash run.sh value_clippingtrial.py cal
bash run.sh value_clippingtrial.py review
bash run.sh value_clippingtrial.py factor
bash run.sh value_clippingtrial.py details
bash run.sh value_broadcastfile.py CNN
bash run.sh value_airedwords.py CNN
```

### 将地方台替换为全国台，核对问题在单篇报道内的覆盖

CNN 归档可用 2,616 日，缺 2021-06-19、06-20 和 06-23。直接替换时沿用原 KGO 系数，只替换推理输入。第二步重新用 CNN 历史学习读数和是否采纳，原订购不变。第三步在相同的查询词表内重新学习订购。去掉电视的对照也重新估计，保留公告和讨论。只在 1,067 个历史校准时点比较，1,071 个末段时点只生成预测。括号为配对时间块 8 的 95% 区间，差以百分点计，三种子均值和多数票翻转分别统计。

|操作|订购|自主宏 F1|同日等词数自动|差值与区间|多数票改对 / 改错|
|---|---:|---:|---:|---|---:|
|沿用 KGO|74|77.921|77.924|−0.002 [−0.324, +0.311]|0 / 1|
|只换 CNN|74|77.928|77.948|−0.021 [−0.276, +0.194]|1 / 2|
|CNN 重新学习采纳|74|78.014|77.915|+0.099 [−0.207, +0.497]|1 / 2|
|去电视后重新学习采纳|74|78.007|77.952|+0.055 [−0.147, +0.273]|0 / 0|
|CNN 重新学习采纳与购买|220|77.953|78.189|−0.236 [−0.425, −0.075]|0 / 1|
|去电视后重新学习采纳与购买|210|77.983|78.023|−0.040 [−0.251, +0.143]|0 / 1|

只换台的自主组相对原结果 +0.006 [−0.105, +0.130]。五组自主都低于保留原预测的 78.084%。CNN 重新学习采纳与购买后相对自动差值的 36 项校正区间为 [−0.586, −0.020]。精确配对检验只看到一次多数票差异，p=1。不可将训练校准中的单个比较解释成独立结论。

#### 什么样的命中可能有意义

- 先从已经购买的原词表查错。28 次流感问题的 rate 共提到 1,044 次。其中 69 次出现在央行新闻稿，317 次来自演讲、232 次来自货币政策材料、27 次来自声明，流感渠道 23 次。单词命中包含了大量同形异义。
- 对 286 组不同的任务与搜索词，另一轮 9B 只判断哪一个词是必须出现的主题词。分组前看原问题与原搜索词，不给渠道命中和后期得失，对自动与自主用相同提示。实体词必须逐字属于原词表。162 组合格，115 组主动停止，9 组越界或多词。后两种分开记录，不能把解析器报告的 171 条非停止都算成成功。
- 365 种词逐一追溯到单篇公告、去重讨论和半小时电视片段。公告和电视聚合词频与旧索引一致，讨论保留单个帖子内的词是否出现，核对有无命中并逐项检查不超过旧词频。综合索引含 86,251 个公告篇次、2,617,788 条原讨论中的行、51,324 个有效 KGO 时段和 94,446 个有效 CNN 时段。原订购范围更小。
- 旧 74 次自主问题，在原渠道上共命中 4,470 个资料单元。67 次至少有一条资料包含两个不同的词。只有 9 次至少有一条资料含全部搜索词，共 13 个单元。其中日经 3 个时点，流感 6 个时点。多词同现不保证在同一句话里，也不能证明事件成立。
- 9B 将日经的三组词的主体均判为 nikkei，对 flu positive rate 选择停止。因此 74 个已购时点上，要求一个主体词和至少另一个词同现，只有 13 个时点、36 个资料单元符合，其中新闻 29 篇次、讨论 7 条次。按时点、渠道及单元中 365 个索引词覆盖数分层（1、2、4、8、16、32、64 起分箱），保持两侧的命中数量，把主体位置在层内循环错开半圈，仍有 15 个时点、32 个单元。完全均匀的层内置换预期 30.66 个单元。词汇覆盖只是篇幅代理，单例层不能置换。这里尚未比较预测收益。
- 等量自动的 74 次问题全部没有获准主题词，直接套用严格规则会让该对照退化为原预测。要同时保留原始自动、独立自动和同预算语义检索，并用训练初段低频词自动充当主体的对照。后续不以严格组胜过无交付组证明自主搜词有价值。
- 首次预检发现稀疏列顺序、JSON 数字键和电视索引未完成的问题，均在正式使用之前解决。模拟分层置换的单元测试还发现不同层的计数会覆盖。改为累加，用逐层手算的基准检验 270 组区间，重建有误的诊断表 diagnosis_units.csv。未重算模型回答或此前预测。1,233 项测试通过。

#### 自主选题里提到的地缘政治和供应扰动

按 [GDELT 事件数据库](https://blog.gdeltproject.org/gdelt-2-0-our-global-world-in-realtime/)和[字段说明](https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf)补入两次新闻快照。用预测截止前严格超过 1 小时和 6 小时的最近 15 分钟批次，以 2015-03-01 为保守起点。限定原训练期有预测的时点，需 2,396 个不同的批次，2,347 个有公开记录并核对了长度和发布方校验值，49 个未列出。保留最后修改时间及内容散列。档案是机器抽取的事件及来源线索，既没有覆盖全部时段，也不能代替原文或证明报道属实。先核对字段和可用时间，再决定是否可供检索。未上传原始资料。

```bash
bash run.sh test_broadcastreplica.py
bash run.sh value_broadcastreplica.py fit
bash run.sh value_broadcastreplica.py cal
bash run.sh value_broadcastreplica.py review
bash run.sh value_broadcastreplica.py paired
bash run.sh value_dispatchfile.py
bash run.sh value_articleunits.py editions
bash run.sh value_articleunits.py discussion_posts
bash run.sh value_articleunits.py KGO
bash run.sh value_articleunits.py CNN
bash run.sh value_articlerole.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_articlerole.py compute --physical=0
bash run.sh value_articlerole.py finish
bash run.sh test_articlelens.py
bash run.sh value_articlelens.py
```

### 先核实是否命中同一个新闻单元，再核实该单元是不是一篇新闻

#### 原始单元定义的消融

1,067 条重复使用的训练期校准记录。模型与早期四个时段不变，学习是否采纳、是否购买，订购先于查阅。子组在时间、问题位置、词数、扫描额度上匹配。另将完全相同的订单传给不同的计数器。对照保留同日同渠道主体和其余词的命中数量，在按可检索词广度分层后错开位置。超额同现组用实际次数减去同一分层下的随机期望，除以分层超几何方差加 1 后的平方根。仍要求实际命中。结果已保存逐任务宏 F1、受试者曲线下面积、机会校正一致性和均衡准确率。按 56 个主要比较、42 个补充比较和 12 个四格效应分别校正。本轮 230 组包括沿用的强对照。

|读数及调度|新增搜索|命中|变更概率|至少一个种子改类|宏 F1|AUROC|
|---|---:|---:|---:|---:|---:|---:|
|保留强自动|0|0|0|0|78.084|86.401|
|原 74 次，主体与其余词须同现|74|13|0|0|78.084|86.401|
|重新学习订购并要求同现|154|150|102|17|77.557|86.061|
|同机会、同词数、自动选词|154|78|37|2|77.983|86.391|
|同一批 154 次原词，错开主体|154|150|103|21|77.291|85.887|
|自主词调度与自动词调度分开，自动|474|454|166|9|77.695|86.391|
|有词就查，读完仍可保留|958|647|350|23|77.431|86.106|
|超额同现另行学习|53|53|29|1|78.106|86.421|

- 自主 77.557 ± 0.357，自动 77.983 ± 0.504，均为 691 个查询词。自主 913 次未购、4 次未命中、48 次命中而未采用。与同预算自动相比 −0.427 [−0.803, −0.084] 个百分点，本轮校正后 [−1.101, +0.122]，改对 2、改错 9，精确 p=0.0654。双方都命中的 78 个时点才允许更正，其余回退时，全样本差 +0.075 [−0.051, +0.245]。自动组标普主题判断全部停止，不能只对比此组。相对原强自动 −0.527，校正后 [−1.161, −0.090]，多数票改对 0、改错 9，精确 p=0.0039。时间块 4、8、16 方向相同。
- 对比同订单错开位置 +0.266 [+0.096, +0.466]，校正后 [−0.004, +0.637]。真实同现比乱序少犯错，但两者都低于保留原概率。超额同现 +0.022 [0, +0.072] 仅中间训练种子发生一次改判。不可据此改换主方法。四格的反馈选题 0、反馈写词 −0.502，实际生成选题 −0.312、写词 −0.169。严格同日同位置且四组都有词，反馈两项均 0，生成选题 −0.013、写词 +0.013。复用旧 9B，无新增生成随机种子。
- 标普任务在 75 次查询中有 61 次更正、16 次任何种子改类。其分数从 46.650 降至 43.135。实际下单的是盈利、超预期和上涨相关词。其余 79 次查休斯敦雨情，41 次更正、1 次改类，分数从 79.441 降至 79.265。其他五项没有更正。

#### 原始网页的错误归属

根据 16,817 个已准入财经网页各自的压缩档案摘要、原网址、标题、可用时刻、记录编号与展平正文摘要逐条恢复换行。只读取历史文本与时间白名单，不读收录者追加的价格或分析标签。原文件及每个时间点的旧版本不改动。检查得到的一些标题与其后文本无关，一次抓取含多条其他媒体的报道。把该页叫作同一篇新闻是不准确的。早期按篇命中和命中回报应解释为按网页。

- 保守识别连续的至少两组来源、分标题、内容行。3,067 页只有这些条目，127 页还包含独立的引文或开头。主标题与分标题相同的页面为 0。18,509 条次按首次可见的提供者和标题或相同规范化正文去重，剩 5,864 条。没有把后续版本贴回首次出现的时间。推荐内容可能只是摘要，不能声称均已恢复完整原文。标题或描述开头与主体文本有连续长串匹配 10,419 页，这也是程序性核验，不保证事实为真。其余 3,331 页带主文本但无法确认归属。
- 原 1,216 个标普公告命中篇次含财经网页 1,213、央行演讲 3。其中 1,185 个篇次是纯推荐页，占全部 97.45%。按分标题划开且不添加母页标题，467 个财经网页篇次的主体词和另一个检索词不能在任一单条内容中共同出现。仅 12 个篇次能在通过校验的母页正文中同现。按单句粗筛并要求同时包括超过预期的词形，仅 19 个时点有候选。预测被改变的 16 个时点里仅 1 个有这类候选。这仍不能证明同一公司的已公布盈利高于市场共识。
- 回查原先 strongbed 的 78.564 组合及其等额自动对照。首次交付时两侧在相同 7 个标普时点都接收过纯推荐页。第二次检索没有使用此类页。在这 7 个时点两种方法与各自的共同强自动基础预测相比，任何种子均没有改变类别。不能排除训练、概率或选源受旧网页的间接影响。该数值保留历史研究身份。1,241 项回归测试通过。

```bash
bash run.sh test_articletrial.py
bash run.sh value_articletrade.py fit
bash run.sh value_articletrade.py cal
bash run.sh value_articletrade.py review
bash run.sh value_articletrial.py cal
bash run.sh value_articletrial.py review
bash run.sh value_articletrial.py factor
bash run.sh value_articletrial.py secondary
bash run.sh test_pageparts.py
bash run.sh value_pagecopy.py
bash run.sh value_pageparts.py
bash run.sh value_pageaudit.py
```

### 恢复页面边界后再检验自主搜索

沿用同一批 9B 输出和冻结的未来预测时刻。对 412 种词条件建离线索引，逐条还原原有 197,344 个页面与词组命中，其中 39,307 个仅由跨条拼接产生。这是索引大小，不能算成在线查询次数。只改动财经网页的词匹配，其他来源、模型、预算、费用和交付规则保留。一个网页内的多条命中至多记一次。主处理允许核实过的母页标题及主体，无法确认主体时只用标题和简介，另允许去重后首次出现的单条内容独立匹配。推荐项有时很短，仍可能回填过，不能假定其与母页同期在线。只改准入和用相同训练片段重新估价分别进行。202 组包括复用的 25 组，后段仅留预测。

以下是重复开发的 1,067 个时点，七项等权，三训练种子宏 F1 的百分数均值和样本标准差。AUROC 也用百分数。对比按相同预测时点配对，默认块 8，列普通 95% 区间和预设成组对比的校正区间。改对改错为多数票，区间按种子平均效果，二者可能不同。

|网页处理与决策|宏 F1|AUROC|查询|有返回|改概率|任一种子改类|
|---|---:|---:|---:|---:|---:|---:|
|原页与原购买|77.557 ± 0.357|86.061|154|150|102|17|
|分条归属与原购买|78.020 ± 0.514|86.341|154|146|78|3|
|分条归属与重新估价|78.059 ± 0.504|86.375|79|79|41|1|
|重新估价后同日期同词数自动|77.983 ± 0.504|86.391|79|78|37|2|

- 固定原有 154 次、691 个词，分条归属相对原页 +0.464 [0.189, 0.803]，校正后 [0.068, 1.100]，8 对 0，精确 p=0.0078。仅切开原文本为 77.810。分条后重新估价相对旧页 +0.502 [0.211, 0.855]，校正后 [0.071, 1.154]，9 对 0，p=0.0039。与只改归属相比 +0.039 [0, 0.115]，1 对 0。
- 重新估价后标普 75 次全部不搜，只剩休斯敦 79 次、316 个词。去掉所有这些网页或只保留母页也为 78.059。不能把避开错误信息的收益算成新增新闻的收益。与固定常规 75.812 比 +2.247，校正后 [−0.075, 4.943]。与 77.242 自动基准比 +0.816，区间跨零。与 78.084 强自动组合比 −0.025 [−0.080, 0]，多数票 0 对 0。
- 与同日同词数自动比 +0.075 [−0.051, 0.245]，2 对 0，p=0.50。与自行决定 452 次下单的自动方法 77.742 比 +0.317 [0.075, 0.597]，校正后 [−0.049, 0.829]，6 对 0，p=0.031。保持自主词组、由词频决定主体可达 78.145。选题反馈和写词反馈在本处理下都为零，生成选题 −0.046，生成词 +0.021。严格匹配机会后为 −0.013 和 +0.013。仍无主动检索稳定优势。

### 行情补证的准备

9B 曾提出盘中波动与原油供应扰动等选题，先看外部报价能否为新闻提供独立的反应记录。归档由 [Exness](https://www.exness.com/tick-history/) 提供，按月核实格式、代码与摘要，按 UTC 记录时间排序，去掉非正、倒挂或非有限报价，按买卖均价形成分钟条。每条结束加延迟后必须严格早于截止时刻，预定延迟 5 分钟、1 小时、24 小时。原始文件可能在事后重建，并非首发版本证明。交易商报价不等于交易所现货成交。缺失不补，交易商切换品种或档案变化应显式留痕。同一交易商的不同合约不算不同独立来源。获取与整理独立于所有预测标签，按月续传。已通过 1,250 项测试。

```bash
bash run.sh value_pagematch.py
bash run.sh value_pagetrade.py fit
bash run.sh value_pagetrade.py cal
bash run.sh value_pagetrade.py review
bash run.sh value_pagetrialseq.py cal
bash run.sh value_pagetrialseq.py review
bash run.sh value_pagetrialseq.py factor
bash run.sh value_pagetrialseq.py secondary
bash run.sh test_pagematch.py
bash run.sh value_quotecache.py JP225m
bash run.sh value_quotecache.py US500m
bash run.sh value_quotecache.py USOILm
bash run.sh value_quotecache.py HK50m
bash run.sh value_quotecache.py DE30m
bash run.sh value_quotecache.py JP225
bash run.sh value_quotecache.py US500
bash run.sh value_quoteminute.py JP225m
bash run.sh value_quoteminute.py US500m
bash run.sh value_quoteminute.py USOILm
bash run.sh value_quoteminute.py HK50m
bash run.sh value_quoteminute.py DE30m
bash run.sh value_quoteminute.py JP225
bash run.sh value_quoteminute.py US500
```

### 原财报查询的语义核对，和新增数据的时刻核对

- 对原标普全部 75 次已支付请求核对同一句中的词，61 次有通过旧词匹配的候选，32 次有同句。193 处同句去重到 41 句，每句只让原 9B 读一次。不给预测结果、日期或未来标签。生成器共用的搜索词语法检查对 41 次带竖线的输出均报无效，故另存原输出，在此处按事先锁定的分类与原句引用语法解析。10 句为超预期、1 句不及、3 句为预期、14 句其他、13 句引文未通过逐字核验，分类名称格式错误 0。引文不合规包含撇号不同或过长，不能认定每一条的理解都错了。10 句对应 14 个时点。
- 随后由 Codex 逐条复读，结果单独保留。14 句明确提及已公布盈利超预期，1 句不及，10 句包括前瞻及未发布阶段的讨论，1 句混合多个标题，15 句其余。与 9B 通过原句核验的 10 句超预期仅 8 句重合。混合标题和利润创纪录不直接构成可靠证据。14 句覆盖 18 次原搜索，其中 15 次留有独立条目，母页核实正文为零。原 16 次改类中 6 次有同句话，9B 接受的超预期为零，复读有 1 次但为重复转载。要求独立条目后仍为零。这只说明关联依据薄弱。也不能推出未记录报道不存在、或某一家公司能左右整体股指。这张诊断表不接入任何预测器。没有把人工式复读当成独立真值。
- 读取事先抽取的 [GDELT 事件档](https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf) 2,347 份，地理位置只作为识别线索。严格要求记录入库时刻和档名一致，档案修改时间在一小时预留量内，事件日期只准当天及前日。3,611,011 行中日期不合 101,105 行，含 7,776 行标为 2000 年以前，不事后修日期。另有来源不合规 21,004，数值或编码不合 17。余 3,488,885 行，按规范化网址首次观察去重，保留 829,436 个链接和 3,257,408 条不同的同页事件关系，808,829 个链接有可用路径词。仅为选定窗口内的新闻事件索引，网址词、机器识别参与方、行动及其情绪均不是记者原文。未把追踪字段和原始地址交给模型。
- 行情档只用最早六成输入作一致性诊断。原有 HistData 序列与新交易商的截点需同时考虑原有五分钟可用延迟及一分钟查询预留。第一版 overlap 的比较按可用时刻而非实际计价分钟，不用它判定一致。随后在距离决策超过一小时的窗口核查五分钟变化，四种资产共 1,303 个可比的资产日（不独立）。观察到 424 个最佳偏移为零，879 个为 −60 分钟，没有一个是正偏移。后者意味着原序列对应更早的报价。该模式在本段与伦敦夏令时一致，不等价于已查清提供商的技术规则。应使用 calendar_check.csv 的 eu_agrees。第一版 changes.csv 的 calendar 和 regime.csv 的 eu 把秒直接与分钟比较，这两列作废，后续只读取原偏移量重算。其余列无改动。
- 美国指数与可见现货输入比，夏令阶段 197 个匹配时点的绝对价差中位数为新报价 9.24 个基点、旧报价 23.21、让新报价再滞后一小时 23.59。其他阶段 105 个时点分别为 8.22、7.54、16.82。无事后平移或覆盖旧版本。新行情需要共同自动对照、同钟对照及滞后一小时敏感性，不能把更新频率或时差当成新闻价值。东京现货小时核对参考 [交易所说明](https://www.jpx.co.jp/english/corporate/news/monthly-headline/202411.html)，纽约参考[交易时段](https://www.nyse.com/trade/trading-information)。本节不再评分。1,257 项单元测试通过。

```bash
bash run.sh value_claimcheck.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_claimcheck.py compute --physical=0
bash run.sh value_claimcheck.py finish
bash run.sh value_claimaudit.py
bash run.sh value_dispatchindex.py
bash run.sh value_quotecheck.py
bash run.sh value_quotelag.py
bash run.sh value_quotetime.py
bash run.sh test_claimdispatch.py
```

### 让检索词尝试区分两个可能的结果

上一轮的问题是，只要出现“盈利”就可能让预测发生变化。这轮要求先提出可以区分两个结果的事件，对优先结果和次优结果分别写相同数量的词。每篇材料只投一次票，两组不同词的命中数相同就不投票。分来源计算两类占比经对数变换后的差值。拟合只用过去资料，用历史分位数归一化，控制初始预测与文档量，再学习有界的类别对数概率变化。也试验只用词是否出现及各单边。本方法不查原论文测试答案，不改变强自动预测、摘要或原始时间。新闻返回与行情补证在此处仍分别处理。

- 语料逐页过滤，仅使用 10,419 份归属校验过的财经主文，不使用推荐项或未经核验的财经主文。与其他出处一共 39,351 份本地材料，另接上节 GDELT，链接去重后共有 15,271,774 对链接与词。其档案晚于三项天气任务的拟合期，三项主要靠过去已保存的当地公报。GDELT 缺口不后补，全球新闻索引与本地材料也可能存在同一事件。所有组使用相同服务范围。逐时点匹配器仅交付已付费的词对。自动基准可按早期与预测残差的相关性稳定程度选词，另有使用统一 Qwen3-Embedding-0.6B 的语义对照。无技能负对照不提供训练词典。
- 在前一段历史建词典与拟合读者，随后一段检查该次检索相对保留预测的概率损失与净改对数。分开向选题和写词步骤交付真实收益、隐去收益、反号收益。后面两个顺序段先学习保留程度再检验是否值得付费。概率修正岭惩罚 8，最少 32 个历史观测，最小支持 12，单类对数增量上限 ln 2。沿用原温度 0、top_p 1、输出 48。训练侧 60 组初始问句严格要求每边三个词只满足 5 组。保留此版，追加对原始输出的对称解析，不重做推理。每边一到三个词，取较短一边的长度，同时避免重复和否定词混淆。41 组本来等长，8 组裁短，11 组失败。新增 35 个非重复的历史读数。真实反馈后 21 次主动停止、13 次选题格式不合、16 次输出符合格式、10 次明确保留原题。其余 26 组中 15 组两边等长，3 组裁短，8 组写词失败。共用 355 组任务内去重的对照与自主词对。缓存按请求文本等去重，9B 新推理 60、180、264 条，均在物理卡 0 上核对 3090 后执行。生成器自带的单查询检查不支持分隔符，本实验全程用双侧语法核验。
- 每笔账都从购买前一刻保留，强制搜索只能在有合规候选时执行。遮蔽组保留当日请求、来源量、命中与成本，隐藏对预测的全部增量。明示用到的字段为返回结构，不是让 9B 重新阅读空文。前后两段共 87 组含复用的 8 个基准。以下只为反复使用的 1,067 个校准时点，末段 1,071 个时点只保存预测，没有用末段结局筛选。

|方案|等权宏 F1 %|AUROC %|新增请求|返回|改概率|任一种子改类|
|---|---:|---:|---:|---:|---:|---:|
|固定常规|75.812|85.493|0|0|0|0|
|旧自动|77.242|86.229|0|0|0|0|
|共同强自动|78.084 ± 0.516|86.401|0|0|0|0|
|遮蔽|78.084|86.401|322|283|0|0|
|双向自主|77.816 ± 0.393|86.286|322|283|132|8|
|相同日期和词数自动|77.819 ± 0.514|86.374|322|293|132|7|
|自动独立下单|78.042 ± 0.367|86.176|692|673|376|30|
|强制搜索|77.796|86.293|581|517|208|9|
|取消返回后保留|77.763|86.334|322|283|283|15|
|两道判断都取消|77.589|86.211|581|517|506|22|

|自主任务|宏 F1 %|AUROC %|κ|平衡准确率 %|
|---|---:|---:|---:|---:|
|纽约|75.249|84.93|0.5091|79.25|
|旧金山|88.270|89.73|0.7654|88.56|
|休斯敦|79.265|85.36|0.5864|78.68|
|标普|46.331|66.55|0.2981|47.74|
|日经|67.990|80.16|0.4610|65.25|
|死亡率负对照|89.593|97.42|0.7923|89.47|
|阳性率|98.012|99.84|0.9602|96.02|

- 自主与等量自动各 980 词，实际各扫描 41,370 条次，自主无可用来源 0，查询没有倾向性结果 39，返回未改 151，从未请求 745。只在纽约 168 次、休斯敦 79 次、标普 75 次购买，分别改类 5、1、2 次。旧金山没有任何可用双向词对，不能把这种情况称为成功学会不搜。独立自动 4,152 词、98,756 条次。配对时间块 8，20,000 次，差值单位为百分点。与等量自动 −0.004 [−0.175, 0.176]，3 对 3，精确 p=1。相同交付 −0.111 [−0.243, 0]，1 对 3，p=0.625。与独立自动 −0.226 [−0.802, 0.307]，6 对 9，p=0.607。相对共同强自动 −0.268 [−0.455, −0.101]，组内多重校正后 [−0.601, −0.024]，0 对 5，p=0.0625。比固定常规高 2.004 [0.557, 3.553]，校正后 [−0.205, 4.694]，25 对 24，p=1。
- 允许不搜索 +0.020，允许保留 +0.053，合并 +0.227，不能抵消相对共同强自动的劣势。四格平均，选题与写词获得反馈分别 −0.046、−0.198。允许 9B 生成主题和词分别 −0.112、+0.122，交互 −0.362。真实日期、词数、机会相同且四方均可参与时，相应为 0、−0.175 以及 −0.021、−0.185。没有可靠正结果。只保留词出现为 78.038，固定原订单去掉全球事件为 77.817，只保留该事件为 78.078。保留网址词去掉角色与行动后，硬预测没有变化。

### 旧训练候选和新行情记录

再次从旧排名器的拟合读数逐一追溯。标普 69 组公告问题在 154 个时点里有 239 个查询与时点组合命中拼接正文，日经 74 组里有 296 个。分别涉及 26 个时点，全部进入旧收益估计的活动行。两组均有 130 个不同时间点出现拼接或未核验主体。阳性率有 38 个时点涉及未核验主体。每一行是一项备选检索，并非已采用的线上行动。旧 78.564 组标普实际下单的七次公告检索，两边使用过的所有问题都在训练时接触过拼接内容。无法将旧表宣传成已清洁的对照。这个归属审查不读训练尾段答案。

按统一决定时刻整理五类报价，分别对齐最近 1、6、12 小时和当日最近的 06 UTC，要求覆盖至少一半的分钟，端点不超过 15 分钟陈旧，延后 5 分钟后严格早于决定时间。记录中间价变动、波动、极差、点差中位数、最大点差与报价频率，另存延后一小时、一天以及在可用情况下换同一提供者另一合约的版本。此处只建档，不读取目标结果。新增测试后共通过 1,268 项。

```bash
bash run.sh value_dispatchdesk.py
bash run.sh value_claimdesk.py restore
bash run.sh value_claimdesk.py create
bash run.sh value_claimdraft.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_claimdraft.py compute --physical=0
bash run.sh value_claimdraft.py finish
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_claimdraft.py embed --physical=0
bash run.sh value_claimdraft.py fit
bash run.sh value_claimparse.py
bash run.sh value_claimedit.py idea prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_claimedit.py idea compute --physical=0
bash run.sh value_claimedit.py idea finish
bash run.sh value_claimedit.py words prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_claimedit.py words compute --physical=0
bash run.sh value_claimedit.py words finish
bash run.sh value_claimtrade.py fit
bash run.sh value_claimtrade.py cal
bash run.sh value_claimtrade.py review
bash run.sh value_claimtrial.py cal
bash run.sh value_claimtrial.py review
bash run.sh value_claimtrial.py factor
bash run.sh value_claimtrial.py details
bash run.sh value_pagehistory.py
bash run.sh value_quoteissue.py
bash run.sh test_rivalevidence.py
bash run.sh test_quoteissue.py
```

### 给两边同一笔公告或报价，再拿走新闻

只在原训练期。已有的强自动背景和检索新闻的回执保持不动。对每种外部测量，先用最早一段的非缺失次数和是否变化来定目录。只能使用预测之前的观测。单条返回计一项，集合统计要求同一份发布、同一覆盖编码且至少两个成员。初次生成时误将表示时段的整数编码当成计数，触发溢出检查，尚未拟合或预测。核实哈希复用三项已生成的天气值及时间，重算布尔交付字段。全新运行不需要旧记录。最终可查的项目数按纽约、旧金山、休斯敦、标普、日经、死亡、阳性顺序为 954、228、525、632、632、0、6。两项金融任务各有 96 个新增字段，来自四份交易商合约，每项有四个窗口六个统计量。死亡为负对照。

仅用已到结果的早期样本估计条件概率之外的剩余变化。用 C1 学正、负方向采纳幅度，C2 在实际采纳条件下估计是否值得订购。放弃查询或保留概率的回报为零。按选择时看不到当期数值的规则订购。每个时点至多追加一项。机读报价只允许在相同订单上干预它的时间或合约，其他公告不变。交易商存档和第二合约均非独立交易所实时报价。与新闻合并沿用已固定的同向取较大、异向相抵的概率比调整规则。遮蔽沿用新闻单号、是否查询、可见回执、命中、来源及费用记录，概率更新完全清零，逐元素断言等于只用新增观测的预测。此处新闻组沿用上次双向查询的 322 次、980 词、41,370 次条目曝光，不重新调用 9B。决策本身没有按当天新报价重新选词。

|原训练期 1,067 个重复校准时点|宏 F1|AUROC|
|---|---:|---:|
|固定常规|75.812|85.493|
|原强自动|78.084|86.401|
|仅再查交易商报价|77.644 ± 0.530|86.206|
|按效用再查一项，不含新报价|77.512|86.458|
|按效用再查一项，允许新报价|77.510 ± 0.348|86.543|
|同一项并加自主新闻，主要比较|77.344 ± 0.253|86.475|
|同一项并加同预算自动新闻|77.426 ± 0.350|86.542|
|同一项并加独立调度的自动新闻|77.778 ± 0.400|86.400|
|同一项并遮蔽自主新闻读数|77.510 ± 0.348|86.543|

- 七任务等权，三训练种子，单位百分点。配对时间块默认 8，附 4 与 16 及成组比较校正。完整逐任务的宏 F1、AUROC、均衡准确率、一致性系数、种子及改判见 report_news 下的 cal 和 diagnosis/contrast/report_news/mechanism。review 仅冻结预测。上述区间只能诊断这一轮，不能覆盖历次方案选择。
- 再查一项共 1,025 次，含交易商 28 次。5 次缺失、203 次不采纳、817 次改概率、40 次任一种子改类。允许报价与不含报价相比 −0.002 [−0.499, +0.290]，多数票 1 对 1。只准新报价共 296 次，命中 290，改概率 204，比同订单延后一小时 +0.167 [−0.275, +0.675]，比不再查的强自动 −0.440 [−0.973, +0.112]。新增测量不能作为新的默认基线。
- 加自主新闻相对遮蔽 −0.166 [−0.339, −0.039]，成组校正 [−0.464, 0]。多数票改对 0、改错 3，精确 McNemar p=0.25。任一训练种子发生变化的时点中，三次纽约用雷暴警告对晴干，一次休斯敦用干旱对雨，一次标普用削减对通胀。词面出现不能证明对应预报期内事件发生。
- 相对同次数、同词数自动 −0.081 [−0.268, +0.082]，校正 [−0.409, +0.169]，2 对 3，p=1。相对独立自动 −0.434 [−1.245, +0.170]，相对原强自动 −0.740 [−1.401, −0.127]。仍不支持自主搜索的预测收益。1,276 项测试通过。

```bash
bash run.sh value_signalbook.py
bash run.sh value_signalresponse.py
bash run.sh value_signaltrial.py cal
bash run.sh value_signaltrial.py review
bash run.sh value_signaltrial.py analyse
bash run.sh test_signalbook.py
```

### 用相同词命中不同事实的历史案例训练提问

**先追溯误判。** 五个受新闻读数影响而改类的时点按原有查询、可见文件版本、命中数量和段落位置逐条恢复，共有 22 条，20 条有可引用的正文，2 条只有路径词。这里的“命中”要求一篇中正反两边出现的不同词数不相等，同一个词重复并不会加票。纽约的 11 份都出现了警告一词，来源包括固定栏目名称和说明，其中 5 份同时提到雷暴和干燥。休斯敦 9 份中包括其他地区、其他时段的冻雨和一条当地低概率预报。标普两条匹配削减的路径分别关乎疫苗接种年龄和校园预算。路径不是文章。这些观察来自已用过的校准段，只作诊断。代码没有针对这些词、日期、栏目或城市设排除规则，提问模块也不读这些案例。

**准入和时钟。** 只准入能定位原文、已核过母页、早于截止点且当时允许查阅的材料，时效上限十四天。去除相同版本的重复段落。链接和编码没有正文，不能进入这次阅读。保留 38,376 份可查材料的 1,151,693 个段落位置，对应 647,226 种不同文本。用原来的 Qwen3-Embedding-0.6B 缓存，只编码以前未见的输入。绝对位置仅供复核。索引不向决策模型暴露未来词频、全库排序或后段标签。死亡任务仍按负对照处理。

**学习和决策。** 六项可用任务共有 60 个原始提问位置。先在历史 A 与 B 中找两段碰到同一个词、结局不同的原文，优先不同文本、同一个词、同一渠道，再兼顾概率距离和命中词的区分能力。60 对都命中同一个词，原概率向量欧氏距离的中位数 0.0424，最大 0.821，因此不能说每一对都严格配平。按时间展示，反馈可见、隐藏或反向。隐藏组仍看到不同结果配对后选出的案例和历史覆盖，无法将其解释成完全没有历史监督。话题和描述分开干预。对每个话题分别写出代表两种情况的示例句，用于找真实段落。示例本身永远不能充当证据。原模型和解码设置不变，9B 不更新神经网络权重。

- 180 个选题提示。真实反馈组 33 个主题、27 个停止。随后所有分组共 452 条不同的写句提示。真实反馈组 22 对有效、10 对重复、1 对解析失败，其余 27 个话题已拒绝。日经没有通过格式与差异要求的自主句对。每个不同提示只推理一次。训练历史上 22 对有效问题共 8,110 次有返回的可试机会，5,202 次两边找到同一段，占 64.1%。一次命中是一个候选问题在一个时点上的离线反馈，不能作为线上调用量。
- 每次订购对同一批材料做两次向量查询，各看一个返回。两种情况的最佳相似度差只代表文本更像哪一边。通过较早历史估计扣除强自动预测可解释成分后的增量，保留方向和效用学习、可放弃和可保留的选择。单独禁用一边、要求两段不同、互换原文、遮蔽正文和强制下单。互换时保持读者问法、概率估计和采纳幅度不变，改用对方搜索交回的两段。如双方看到同一组段落，概率应逐元素相同。遮蔽保留请求、可用来源、候选规模、交付与段落编号，不输入语义更新。
- 同预算自动组在相同日期、相同位置，用目标对、语义词对、基于历史误差的统计词对中收益最高者。独立自动可自行决定日期和问题位置。语句长短不同，等预算只指查询次数、可检索段落范围和阅读位置，不代表等推理时间。任一侧停搜都保留分母。四格效应依次区分选题反馈、写句反馈及实际使用自拟话题和自拟文字。除全体决策效果外另列四格都可运行的同机会干预。后者遇到无法执行的位置，四组同时保留原预测。

```bash
bash run.sh value_hitcontext.py
bash run.sh value_linebook.py catalog
bash run.sh value_linebook.py inspect
bash run.sh value_linememo.py
bash run.sh value_lineask.py idea prepare
bash run.sh value_lineask.py idea compute
bash run.sh value_lineask.py idea finish
bash run.sh value_lineask.py words prepare
bash run.sh value_lineask.py words compute
bash run.sh value_lineask.py words finish
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_linebook.py fit --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_linebook.py cal --physical=0
bash run.sh value_linerequest.py show
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_linerequest.py embed --physical=0
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_linebook.py review --physical=0
bash run.sh value_linerequest.py fit
bash run.sh value_linevalue.py fit
bash run.sh value_linevalue.py cal
bash run.sh value_linevalue.py review
bash run.sh value_linetriage.py cal
bash run.sh value_linetriage.py factor
bash run.sh value_linetriage.py review
bash run.sh test_linevalue.py
```

### 交换找到的正文与解读规则

同一批 1,067 个反复开发的训练校准时点，七任务等权，三训练种子。41 组含原有三组对照。44 个主比较和 15 个四格比较分别做成组校正，时间块 8，另存 4 和 16。按新订阅次数计费，原有强自动背景的已有开销未记入增量。各任务宏 F1、均衡准确率、一致性系数及 AUROC、种子在 trials/reverse_cases/cal，区间与精确检验在 diagnosis/contrast/reverse_cases/factor。已通过 1,290 个测试。

|追加操作|宏 F1|AUROC|订购|有返回|改概率|任一种子改类|
|---|---:|---:|---:|---:|---:|---:|
|固定常规|75.812|85.493|0|0|0|0|
|原强自动|78.084 ± 0.516|86.401|0|0|0|0|
|自主|77.888 ± 0.606|86.421|191|191|106|3|
|同日同位置自动|77.886 ± 0.545|86.432|191|191|109|8|
|独立调度自动|77.711 ± 0.450|86.232|615|592|345|17|
|自动查，自主解读|77.918|86.420|191|191|119|4|
|自主查，自动解读|77.512|86.409|191|191|89|8|
|遮蔽两段的语义内容|78.084|86.401|191|191|0|0|
|有有效提问就查|77.903|86.463|760|747|341|11|
|直接用两条历史句子|78.355 ± 0.454|86.274|172|161|112|9|

实际自主订购集中在旧金山 190 次和标普 1 次。与同预算自动组各计算 39,074 次余弦相似度，分别有 94 和 95 次双向命中同一段。自主 876 次不查、85 次有返回且保留原概率。与常规相比 +2.077 [0.671, 3.532]，校正后 [−0.143, 4.555]。与原强自动或遮蔽相比 −0.196 [−0.452, 0]，多数票改对 0、改错 2，精确 McNemar p=0.5。与同预算自动相比 +0.003 [−0.335, 0.347]，校正 [−0.629, 0.644]，3 对 2，p=1。与独立自动相比 +0.177 [−0.178, 0.513]，5 对 3，p=0.7266。与无条件发起 1,025 次查询包括无自拟内容时自动补位相比 +0.117 [−0.187, 0.422]。

|四格平均增量，百分点|前一项|后一项|交互|
|---|---:|---:|---:|
|反馈训练选题、反馈训练写句|−0.182|−0.014|−0.177|
|限定共同位置的两种反馈|−0.098|−0.035|−0.001|
|自主选题、自主造句|−0.071|−0.102|−0.238|
|限定共同位置的两种生成|−0.098|−0.098|−0.196|
|换成自主检索、换成自主解读|−0.202|+0.205|+0.344|

最后一行检索区间 [−0.566, 0.068]，解读 [−0.029, 0.528]，交互校正后 [−0.068, 1.037]。仅换自主解读和仅换自主检索的方向相反。直接用历史句子是额外对照，日经 +2.323、标普 −0.426，其余五项不变。日经 66 次下单都使用同一对片段，内容涉及价格增长和企业个股等，无法证明可迁移。配对后胜过弱对照不足以支持搜索不可替代。

### 从共用少数问法改为在每个预测时点提问

上一轮 reverse_cases 的训练尾段已按 41 组封存 1,071 条预测，无后段评分。下面的 A、B、C1、C2 是原训练最早六成内部既有的有间隔时间段，均使用已有预测。A 与 B 包括负对照共 1,633 个时点，另有 C1 与 C2。A、B 交界和后续交界只保留当时已经到期的案例。两次生成同一主题并不保证取回有用材料。例如双向问题试验的校准段，旧金山实际使用的 190 次均提出同一大气河问题。

- 用 9B 对 A、B 内可用六任务全部 1,572 个时点逐次提问。每条只给历史摘要的前 620 字符、已有常规字段名称、三种子共识的首选与另一可能类别及其平均概率、原任务口径。没有当日检索返回，不告知未来日期或结局。输出自由的主题和具体搜索短句，也可放弃。相同主题与短句、无法解析和主动停止分开记。单凭提问不同不能证明有收益。
- 最初自动比较包括单独原问题、原问题加历史摘要和原问题加两种可能的类别与判定规则。每次只取可见正文中最高余弦相似度的一段，举证上下文在同一份材料内扩展到不超过 880 个字符。完全相同段落只留较新的一份。仅旧问题加主题、仅加检索短句以及都加入的三组是早期回放选项。查询计一次，各候选都需要产生真实返回。标题不能代替检索正文。没有正文则保留原概率。
- 所有方法共用原 9B 阅读器。给原问题、截止及目标区间、判定口径、发布机构、标题和返回片段，不告诉它搜索词和方法。相同提示只读一次。在每类的强弱信号、相似但不可区分、无关或时段不合之中判定。最后两类获最高概率则退回初始预测。首个反馈只用 A 段自动返回学习读数与原预测之间的关系，在 B 段计算回报。相同一天多种查询交回同一段时只给一次拟合权，同一天权重合计为 1。每类强、弱信号分别记 1 和 0.5，扣掉类均值及根据原概率可预期的部分，剩余方向只学一个非负缩放，先在早期取 Fisher 一步估计，最大对数几率位移为 log 2。预设的零增量操作始终可用。1,302 个单元测试通过。
- 以下为第一阶段的复现顺序。脚本按已有输出校验并继续。此提交时来源阶段正在执行，完成标记、样本费用及分析另核。

```bash
bash run.sh value_daydraft.py prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daydraft.py compute --physical=1
bash run.sh value_daydraft.py finish
bash run.sh value_daylookup.py preset source prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daylookup.py preset source encode --physical=0
bash run.sh value_daylookup.py preset source search
bash run.sh value_daylookup.py preset source inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daylookup.py preset source read --physical=0
bash run.sh value_daylookup.py open source prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylookup.py open source encode --physical=1
bash run.sh value_daylookup.py open source search
bash run.sh value_daylookup.py open source inspect
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylookup.py open source read --physical=1
bash run.sh value_dayanswer.py preset
bash run.sh value_dayanswer.py open
bash run.sh test_dayanswer.py
```

### 把历史选题、返回和实际回报交给下一次提问

A 和 B 合计 1,572 个候选的首次起草中 1,386 个给出两部分，186 个主题和搜索短句相同，0 个明确拒绝。在休斯敦 348 条中完全相同的草稿有 285 条，日经 140 条两部分均有效的草稿仅出现 1 个主题，不能仅按生成次数统计多样性。常规单独问题在 B 的 175 个纽约时点有 132 个直接读数，在标普及日经的各 114 个时点仅有 4 和 1 个。读数仅代表模型判为有方向，未验证正确率。

1. 保存 B 中每次提案、返回正文片段、阅读结论、相对原概率的半 Brier 损失减少量、净改对数和已经到期的结局。后面的时点先按原预测分布和常规摘要相似度取两个近邻，优先取不同主题。选近邻时看不到奖励大小。直接重用过去最相似有效提案也作为单独对照。
2. 对每个合资格时点各请同一个 9B 起草两次。两边看到的较早两次尝试及片段一致。一边额外看到真实回报和较早的结局，另一边将二者隐藏。因此该对照检验联合反馈。这里没有更新 9B 参数。每个提案可明确停止。把两段相同的提案仅执行一次的做法单列，不作为主方法。主题与短句的删减实验采用同一组生成结果。
3. C1、C2 记录全部候选的真实回报，用于训练事先是否购买、事后是否保留的策略。校准段和尾段仅准备常规查询向量来匹配 B 的历史案例。校准和后段对外部材料的执行单必须单独先锁定。对照所用的两个物理卡仅限 RTX 3090，命令可按资源分开运行。1,307 项单元测试通过，以下含待执行步骤。

```bash
bash run.sh value_daylookup.py preset cost prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylookup.py preset cost encode --physical=1
bash run.sh value_daylookup.py preset cal prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylookup.py preset cal encode --physical=1
bash run.sh value_daylookup.py preset review prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylookup.py preset review encode --physical=1
bash run.sh value_daylookup.py preset cost search
bash run.sh value_daylookup.py preset cost inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daylookup.py preset cost read --physical=0
bash run.sh value_daylessons.py build
bash run.sh value_daylessons.py cost prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylessons.py cost compute --physical=1
bash run.sh value_daylessons.py cost finish
bash run.sh value_daylessons.py cal prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylessons.py cal compute --physical=1
bash run.sh value_daylessons.py cal finish
bash run.sh value_daylessons.py review prepare
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_daylessons.py review compute --physical=1
bash run.sh value_daylessons.py review finish
bash run.sh test_daylessons.py
```

### 搜前不花、搜后不改以及同一件证据的复用

日期提问法在获得新一轮校准分数前确定以下分析。

- 在 B 段已到期的 791 次提案中，三个天气任务各 175 天。用自拟题目和短句时出现直接读数的次数按纽约、旧金山、休斯敦顺序为 85、125、152 次，仅使用原问题为 132、136、155 次。自主合计净改对 3 次，原问题 0 次，都是三训练种子净数量的平均值。其他任务没有非零修正。此处尚未进行反馈学习，不能归因于训练。
- 给较晚的每个时点四次独立起草机会，分别用于四个消融，单组只使用对应的一次。除真实和隐藏反馈外，未训练对照完全不看示例。错配对照保持回执不变，将已到期的真值与相应的两份得失作为一组在同任务内重新分配，保持提案状态、能否修正和是否同一返回。单例没法错配。使用同一随机种子 2026，严格先打乱 B，再为每个时点取相同的两个近邻。相同提示的结果按完整内容散列复用。C1+C2、校准和尾段中四组分别有 4,224、4,100、4,112 个提案位置。其中新增的两个对照可以复用前两组的 103、117、161 个位置。
- 每天对相同的 13 种请求，C1 用已完成 B 的自动查询估计按原领先类别的正负方向各采纳多少，C2 仅增加已到期 C1 的自动查询，校准及尾段再加入 C2。估计使用概率损失的一次项与二次项之比，截断于 0 到 1，每个方向至少 12 天。语义相同按阅读器输入去重，最多每天一票。逐步更新阅读器时只用更早自动组。由此相同日期买到同一段，支持程度与采纳不因是谁提出而变。
- 以 C1 和 C2 顺序回放的实际回报学习是否值得先付费。对同日历史原概率相近与全部过去两种估计均能降低概率损失、且无净伤害时才有正价值。无查询与保留原预测都为零收益。主方法仅用真实反馈下的完整查询，未提交或价值不足直接不查。对方可以按自己的判断从任务问题、问题加摘要、问题加竞争类别三者中选择或放弃。另按主方法精确匹配买入日期并在这些天选最有价值的自动请求。搜索池、一次付费、一段上限 880 字符、同一阅读器相同，不等同于生成模型调用和词数相同。独立选自动或自主、在自动放弃时补位、强制订购、不能缩减修正都是单列对照。
- 一种遮蔽保留检索记录但将外部增量置零，另一种要求 9B 真正重读同日同一返回的发布时间、机构和标题，不提供正文，原有系数不变。后一项检验正文在固定阅读流程下的贡献。两种都保留原始预测问题、口径和目标时段。代理性或不相关的回答不强制改变原概率。另有一个主动拒绝和格式无效都改用基本问题的强制检索对照。
- 四组四格分析均以全部日期为分母。前两组拆开主题和搜索短句，在真正购买及全部有效提案上分别估计。后两组在两种提案都完整时交换有反馈和隐藏反馈的主题与短句。交叉拼接不保证自然，解释为已生成字词的替换效应。每一组的四个方案都没有有效提案时保持原预测。除三项原有基线外共 54 种干预，成对比较和 12 项四格主效应及交互分别作多重比较校正。原训练尾段只生成预测。使用相同日期表、分块、三种子及保留规则。共通过 1,317 项单元测试。以下包含未结束的阶段。

```bash
bash run.sh value_dayblind.py cost prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dayblind.py cost compute --physical=0
bash run.sh value_dayblind.py cost finish
bash run.sh value_dayblind.py cal prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dayblind.py cal compute --physical=0
bash run.sh value_dayblind.py cal finish
bash run.sh value_dayblind.py review prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dayblind.py review compute --physical=0
bash run.sh value_dayblind.py review finish
bash run.sh value_daychoices.py teaching cost prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daychoices.py teaching cost encode --physical=0
bash run.sh value_daychoices.py teaching cost search
bash run.sh value_daychoices.py teaching cost inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daychoices.py teaching cost read --physical=0
bash run.sh value_daytrade.py fit
bash run.sh value_daytrade.py cal
bash run.sh value_daytest.py committed cal prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daytest.py committed cal encode --physical=0
bash run.sh value_daytest.py committed cal search
bash run.sh value_daytest.py committed cal inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daytest.py committed cal read --physical=0
bash run.sh value_dayheader.py cal inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dayheader.py cal read --physical=0
bash run.sh value_daytest.py cal
bash run.sh value_daytrade.py review
bash run.sh value_daytest.py committed review prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daytest.py committed review encode --physical=0
bash run.sh value_daytest.py committed review search
bash run.sh value_daytest.py committed review inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_daytest.py committed review read --physical=0
bash run.sh value_dayheader.py review inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_dayheader.py review read --physical=0
bash run.sh value_daytest.py review
bash run.sh value_daytest.py factor
bash run.sh test_daytrade.py
bash run.sh test_daytest.py
```

### 补录在当时已经存在的公共时事摘要

有时间的 5,337 条原训练记录合并为 2,162 个不同决策时钟。两个金融任务最早各一条无有效截止，保留空记录，不猜测时刻。两个金融问题的 C1 与 C2 各 153 天，其中可见已核验新闻的只有 33 天。自动问题、摘要与类别三种请求在各自的 C2 都只有 180 次返回，阅读器没有一条判断为直接信息。抽查能看到央行举办校园活动的通知，单靠发布机构无法确认内容有用。

按 [MediaWiki 的历史版本接口](https://www.mediawiki.org/wiki/API:Revisions) 只获取截止至少一小时前已发布的英文时事页，单线请求并限速，记录实际 revision、页面、署名历史链接和抓取摘要，遇到故障按截止时间继续。按 UTC 取截止减一小时再减一秒当天的页，向过去查。时间不合、无版本、不提供正文等情况记为空。示例可查看[原始历史页](https://en.wikipedia.org/w/index.php?oldid=515535053)。每个有外部出处的独立完整项目正文作为一个单元。保留出处地址与当日上层标题，无出处的标题本身不能作为新闻。过长或解析不清的句子舍弃。来源为英文维基百科贡献者，按 [CC BY-SA 条款](https://en.wikipedia.org/wiki/Wikipedia:Copyrights) 在本地保留出处和修改历史，不随代码发布。该摘要库不证明发布者原文完整，也不回填入已锁定的 date_request。此前的 38,376 份可核实文件及片段仍保留原时间口径。当前抓取进行中，完成数以核对后的元数据为准。

### 检查读数是否能说明常规概率遗漏了什么

仅看校准之前。休斯敦 B 段的 175 天有 59 天满足目标。自拟完整查询有 152 个直接判断，135 个偏向下雨，但在这 152 天只有 62 个判断与结局一致，同日原概率最大类符合 113 次。不能将读数当成最终分类。

- 等成本下对已经返回的同一段做诊断。原来的直接读数先扣除常规预测可以解释的成分，再学非负缩放。新增估计先分别从报告特征、真实残差中去掉常规概率及周、年周期可预测部分，按日去重，岭惩罚 8，限制最大类别对数位移。只使用前面已到期的自动查询。对照包括全套阅读分数、命中中心段的本地 Qwen3-Embedding-0.6B 向量、二者合用。保留不看阅读器拒绝的版本作为故障诊断。
- 三种自动请求等权，六个可采购任务按时点合并。正值表示每次订购的半 Brier 损失下降，数值乘一千。B、C1、C2 上原读数为 +0.270、+0.161、+0.759，重新拟合整套阅读分数为 −0.126、−0.443、+0.993，中心段向量为 +0.405、−0.392、−0.335，两者合用为 +0.249、−0.678、+0.761。后两段即使原读数概率损失下降，净纠错仍未转正。向量学习未表现稳定改进，保留既定方案，不使用这些结果改动即将评估的查询。测试累计 1,324 项通过。

```bash
bash run.sh test_wikinews.py
bash run.sh value_wikiclock.py sample
bash run.sh value_wikiclock.py fetch
bash run.sh value_wikiclock.py offline
bash run.sh value_wikinews.py parse
bash run.sh value_wikinews.py verify
bash run.sh test_daybench.py
bash run.sh value_daybench.py screen
```

### 结果反馈究竟改变了提问还是只改变了出手频率

C1 和 C2 是顺序训练回放。1,056 个有资格的时点加 42 个负对照，所有方案在同一张表上。提案环节的两批 9B 分别新增 2,112 和 2,009 条结果，重复的 103 个提案只取一次。生成器的单问句语法报告 invalid 不能直接当作失败，本试验使用预先定义的双段解码。除停止、主题短句相同外，没有其他格式失败。额外 913 种搜索文本新增 804 个向量。对 1,677 条相异的非自动阅读请求，只有 781 条需要新推理。自动组的 1,891 条单独计算。

|提问时看到的信息|主动停止|两段重复|完整提案|有正文|方向直接|读后改概率|任一种子改类|三种子平均净改对|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|无历史案例|0|89|967|923|523|324|9|−0.33|
|相似案例，隐藏结果|620|42|394|376|222|124|4|−1.33|
|打乱回报及结果|487|42|527|479|213|119|4|−0.67|
|相似案例，真实回报及结果|451|49|556|507|233|130|4|−0.67|
|自动直接查任务问题|不适用|不适用|1,056|998|602|391|10|+0.67|

表中执行全部完整候选，读后已经应用较早日期学习的保留规则，尚未应用最后的购买决策。真实和错配回报中，日经两边都起草成功的 115 天，0 天改变主题，41 天改变搜索短句。真实反馈的 126 条日经提案中 124 条都用同一主题。两个金融任务的 259 条完整提案合计只有 7 条被判断为直接信息，且早期支持不足，0 条能进入概率更新。有效请求增加不能说明学会了选题。

### 同一批问题查到发布数值变化会怎样

先在训练段检查一个假设，额外信息能否由“新版本相比上一时点的变化”提供。每一条记录都要求确实新发布，同一出处、对象和量，值有变化。这里比较相邻预测时钟旧、新发布值，可能对应滚动目标，不能一概当成对同一目标的修订。不能向前寻找任意较早基准以填补缺额。第一次预检在纽约发现一个共用截止的相邻目标对，旧金山有十二处。现按严格较早的截止对齐，如果上一时刻不唯一，直接拒绝计算差额。没有重新执行已完成的生成与正文阅读。

检索只看 2,087 种公开量名，使用冻结提案，最高余弦相似度匹配一条确有更新的单项。候选来自已存站点和区域公告、交易商与指数及行业行情、卫生周报，需要区分这些记录与独立的新闻文章。统计量和变化值不影响相似度，变化是否存在会影响候选集合。对选出的相同项目，比较读取变化与读取当期水平，均用此前已经结算的原预测残差估计方向，未使用后面的保留决策。搜索正文是另一份检索结果，仅作旁证。

|训练提案|确有数字变化|变化的累计半 Brier 收益|水平的累计半 Brier 收益|变化净改对|水平净改对|
|---|---:|---:|---:|---:|---:|
|自动原题|1,049|−1.673|+2.271|−2.67|+0.67|
|加摘要|1,049|−0.319|+1.558|−1.67|−1.33|
|加竞争类别|1,049|−1.561|+2.323|−3.00|+1.00|
|完整自主提案|549|−0.796|+1.172|−0.33|−2.67|

日经自拟完整查询 126 次，有 110 次取到交易商记录中的最大相对买卖价差。交易对象相符仍可能不回答涨跌。阳性率问题也能取到死亡率，这不构成同一指标。上表不支持用数值匹配成功率作证据，原定正文消融不作更改。1,328 项测试通过。

```bash
bash run.sh test_eventchange.py
bash run.sh value_eventchange.py audit
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_eventchange.py encode --physical=0
bash run.sh value_eventchange.py cost
bash run.sh value_changescreen.py screen
```

### 早期最有用的量到下一段还能用吗

只用 A 至 C2 训练回放。在每个时点对单独字段做相同的有界修正。比较只扣掉原概率能预测的部分，再额外扣掉年和周周期能预测的部分。两套系数都只用已到期的较早记录。按 B 段累计半 Brier 收益最大的单一字段锁定，同一字段在 C2 的三训练种子平均净纠错如下。这里假设每次都读该字段，尚未给自主查询使用，不代表实际费用或正式预测结果。

|任务|原读法|扣除日历后|
|---|---:|---:|
|纽约|+0.33|0|
|旧金山|+0.67|−1.00|
|休斯敦|−11.00|−1.33|
|标普|+0.67|−1.00|
|日经|+0.33|+0.67|
|阳性率|0|0|

休斯敦最初选出的蒙哥马利分区最低气温，B、C1、C2 段累计半 Brier 收益 +3.423、−0.537、−2.850，扣除日历后为 +0.978、+0.249、−0.187。全部单项 B 对 C2 收益的相关系数从 −0.704 变为约 −0.30。控制周期能减弱这一次反转，但没有解决跨期排序问题。保留训练目录中相同服务和量下多个对象的平均结果。逐字段并非独立重复，且基准记录与行业记录含重叠对象。死亡率负对照不用于选择。三个增补测试确认缺失、时间边界、未来标签均无贡献，共 1,331 项通过。

```bash
bash run.sh value_daystability.py diagnose
bash run.sh test_daystability.py
```

### 只改变当时可以搜索的新闻范围

原训练拟合期的问题保持原样，先做覆盖和实际预测的顺序回放。新增材料来自可追溯的时事页，按每条完整项目正文检索。只查在本训练记录的一个决策时钟已经截取的旧版本。即使一条历史版本的实际保存时间很早，若是以后某次预测才首次收录，也不能提前使用。每次仅向前看七日，按正文去重，保留最近记录。没有为每个自然日单独收齐报纸。原文是社区撰写的新闻摘要，有外部出处，不能当作外链新闻社全文。

- 保留原来的报告库、只用新增摘要以及两者一起查三组。两库合用时各库原有时效不变，沿用同一问题向量，比较两库最高余弦，平局保留原文，结果仍只交付一条。记录新增命中和挤掉原第一条的次数，二者分开。每次预算按一个问题、一份读物，扫描候选数和生成成本未强行配平。
- A 和 B 为初次提问，C1、C2 为学习后的提问，两个阶段的提问不能直接互作反事实。保留同一原题、摘要、竞争类别的自动对照，按每时点对比，C 段另有隐藏结果、无历史与错配结果。三个库版本共用原定 9B 阅读，原来的材料不重新推理。先不改原有读数和保留规则，再用各自更早的自动返回重估，检查扩库引起的分布变化。B 只应用来自 A 的有界增量，C1 才开始采用在 B 学到的读后保留比例。估计每条请求，不用后面的决定反选提前展示的结果。
- 只做训练回放，不改变 date_request 的任何预测。1,336 项测试通过。下列步骤部分尚未执行，检查实物标记后才报告完成。

```bash
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_wirepages.py encode --physical=0
bash run.sh value_wirepages.py index --stage source
bash run.sh value_wirepages.py inspect --stage source
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_wirepages.py read --stage source --physical=0
bash run.sh value_wirepages.py index --stage cost
bash run.sh value_wirepages.py inspect --stage cost
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_wirepages.py read --stage cost --physical=0
bash run.sh value_wirecheck.py audit
bash run.sh test_wirepages.py
bash run.sh test_wirecheck.py
```

### 在看到值之前写出准备核实的对象、量与方向

新增综合新闻快照已下载并离线验证。2,162 个不同时钟取得可核验版本 2,160 个，2 个当时没有可见版本。29,893 条列表项目中，10,926 条没有直接出处、143 条残存标记无法清洁还原、6 条过短，保留 18,818 条带出处的摘要。按正文小写散列计 18,814 种，包含 21,545 个不同的外部链接。18 个时钟当次没有合格项目，七日内可能有早先收入的内容。按正文单独匹配，出现 Nikkei 的只有 3 种、S&P 500 有 7 种，覆盖不代表预测相关性。

**先对准“问的是什么”。** 针对已发现的问收益却拿到价差问题，把最接近的目录名称交给提问者审查，明确可以拒绝它。仅采用最早 A 段真的出现过读数的公开对象和指标，不允许使用当日值和有无发布筛选。沿用相同 9B。最早 B 的 791 个合资格时点，加死亡率负对照一起保留。原提案里两段都有效的有 689 个。只用该问题最接近的单项，有 643 次交付，按既有统计读法不做保留决策，累计半 Brier 收益 +0.261，净改对 −4.00。同一时段自动原题交付 711 次，收益 +0.366，净改对 −4.33。日经初次提案 70 条只拿到一种指标，其中 33 天有值。这组不要求相邻时钟两期变化。

- 允许写新话题及任意新闻检索词，也允许放弃。还可以预先写出需要独立检查的发布对象、量名，以及异常偏高更支持两个竞争结局中的哪一方。编号只用来描述可复核字段，对象和量必须有联合历史。更新时没有对应读数、历史不足或无法解码时不拿其他数量代替。明确区分可执行字段、只查新闻、主动放弃和语法错误。
- 已确定读法共用历史拟合的同一有界修正。一个版本照常读，另一个要求针对两个候选类别的增量之差与模型事先声明的偏高方向及实际意外程度相符。单独保留反向一致性组。不会用预测之后的收益强制更改方向。其余对照按同一个对象替换量，或在同一个发布服务内按相同量改换对象。邻项不存在则放弃，所以这是可用性也可能不同的破坏性对照。仅凭编号可执行不能证明语义正确，不能归因为写搜索词的价值。
- 当前先做 B 段回放，记录动作、命中和收益供更晚日期学习。此步骤不把公开数值当作新闻命中。不改变既有的日期提问主消融。1,342 项单元测试通过。以下为本阶段执行顺序，含将要执行的任务。

```bash
bash run.sh value_clueorder.py prepare
bash run.sh value_cluepast.py suggestions
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clueorder.py compute --physical=0
bash run.sh value_clueorder.py finish
bash run.sh value_cluepast.py contracts
bash run.sh test_clueorder.py
bash run.sh test_cluepast.py
```

### 逐时点提案的 57 组配对结果

七项等权、三个训练种子，在反复使用的 1,067 个原训练期校准目标上计算。42 个死亡率负对照保留不查。以下 F1、AUROC、平衡准确率用百分数表示，κ 乘 100。标准差只跨原训练种子。一次 9B 温度零解码，不能把三份相同提问说成三次独立实验。拒绝查询及无返回也保留在分母。

|方法|宏 F1|AUROC|κ×100|平衡准确率|付费|缺失|改概率|至少一种子改类|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|固定常规背景|75.812 ± 0.959|85.493|59.879|75.654|—|—|—|—|
|上游强模型|77.242 ± 0.788|86.229|61.683|77.318|—|—|—|—|
|已含自动读数的共同起点|78.084 ± 0.516|86.401|62.979|78.348|—|—|—|—|
|自动自行决定查不查|78.039 ± 0.479|86.414|62.889|78.303|254|0|120|2|
|同日同预算自动|78.011 ± 0.467|86.423|62.845|78.336|61|0|29|3|
|自主真实反馈|78.011 ± 0.467|86.424|62.845|78.336|61|0|27|3|
|已购材料只给标题、机构和发布时间|78.084 ± 0.516|86.401|62.979|78.348|61|0|0|0|
|隐藏回报和结果|78.055 ± 0.453|86.414|62.929|78.362|47|0|20|2|
|打乱回报和结果|78.055 ± 0.453|86.424|62.929|78.362|54|0|26|2|
|不提供案例|78.039 ± 0.479|86.410|62.889|78.303|193|0|101|2|
|执行所有完整自主提案，读后可保留|78.011|86.479|62.845|78.336|592|23|125|3|
|完整提案同日同量自动，读后可保留|78.011|86.459|62.845|78.336|592|23|138|3|
|强制搜，不完整提案退回原问题|77.944|86.510|62.713|78.279|1025|26|318|6|
|强制搜，同日同量自动|77.944|86.488|62.713|78.279|1025|26|331|6|

**回退账。** 4,100 个提案位置实际新增 2,050 和 1,933 个生成结果，双段语法下真实反馈有 383 次主动停止，50 次两段重复，592 次完整。隐藏反馈有 517 次停止、32 次两段相同、1 次长度不合、475 次完整。错配和无历史有效提案 587、905。926 条不同查询新增 448 个向量，阅读按完整提示去重，正文 2,004 条，去正文 1,204 条。完整提案中 531 次未购买。61 次实际购买全在纽约，8 次无关，26 次有信号但保留原预测，27 次实际改概率。其余 1,006 个时点没有这笔额外费用。去正文仍保留任务、目标窗口、分类规则、到达时刻、机构和标题，61 次均被判为不适用。另一遮蔽组保留原阅读记录但将更新置零。固定背景、已有自动数值以及新增文字费用分开，表内付费仅计新增查询，不能当作全部计算量。

|任务|数目|自主宏 F1|AUROC|κ×100|平衡准确率|同预算自动宏 F1|共同起点宏 F1|
|---|---:|---:|---:|---:|---:|---:|---:|
|纽约|226|76.120 ± 0.705|85.231|52.592|79.991|76.120|76.632|
|旧金山|226|88.270 ± 1.540|89.733|76.541|88.557|88.270|88.270|
|休斯敦|226|79.441 ± 0.490|85.494|58.981|78.870|79.441|79.441|
|标普|148|46.650 ± 0.464|67.082|30.439|47.938|46.650|46.650|
|日经|148|67.990 ± 2.099|80.163|46.102|65.253|67.990|67.990|
|死亡率|42|89.593 ± 2.796|97.424|79.235|89.470|89.593|89.593|
|流感阳性率|51|98.012 ± 0.000|99.843|96.025|98.276|98.012|98.012|

**作者换了，证据和决策换了多少。** 同预算自动和自主的 61 条里，32 次阅读提示完全相同，29 次不同。15 次概率不同，没有一次最终分类不同。扩到 592 个完整提案，569 次共同命中，285 次提示不同，108 次概率不同，分类仍一致。强制 1,025 次时，999 次共同命中，301 次提示不同，118 次概率不同，分类一致。按多数票，相对共同起点的 2 次误改都出自纽约。若按任一种子改类计，共 3 个时点。不同口径不能相加。

|自主减参照，单位为百分点|宏 F1 差|配对 95% 区间|该轮同组校正区间|多数票改对 / 改错|精确 McNemar p|
|---|---:|---:|---:|---:|---:|
|常规|+2.199|[+0.739,+3.745]|[−0.155,+4.935]|25 / 21|0.659|
|共同起点或只读标题|−0.073|[−0.257,+0.081]|[−0.433,+0.172]|0 / 2|0.500|
|同日同预算自动|0|[0,0]|[0,0]|0 / 0|1.000|
|自动自行决定|−0.028|[−0.224,+0.147]|[−0.406,+0.246]|0 / 2|0.500|

配对日历时间块长 8，20,000 次重采样。块长 4、16 时同预算差仍为 0。全样本四格主效应按另外 12 项校正。真实反馈下，把题目与检索词分别加到原自动问题，固定 61 次购买，题目 −0.0189 [−0.0929,0]，检索词 +0.0189 [0,+0.0929]，交互 +0.0378 [0,+0.1858]。扩大到 592 次提案，题目 −0.0023 [−0.0859,+0.0854]，检索词 +0.0023 [−0.0854,+0.0859]。另将真实反馈和隐藏反馈的题目与检索词交叉拼接，在共同可拼接的 41 个已付费和 437 个有效提案时点，两个主效应与交互在全体目标上均为 0。因原始标签和回报一起隐藏，无法归因于某种训练奖励。没有独立的自主增益。

**事后检查。** 校准表中“执行所有有效请求并取消读后缩减”达到 78.106，比共同起点高 0.022 [−0.200,+0.254]。直接拿它与仍会缩减的自动对照比较会混入读法差异。通过完全复用原始输出、给双方同一天相同规则，592 个有效提案对自动只高 0.050 [−0.102,+0.232]，多数票 1 改对、1 改错，p=1。若每次都查且去掉缩减，提案无效时回到原问题为 +0.163，统一回退到自动同一问题则只剩 +0.051 [−0.100,+0.232]。这个检查在看到分数后才提出，没有新增推理，全部仅作诊断。反复开发中的校正没有涵盖历次尝试，不能作为独立确认。原训练末段仅生成预测。

下列脚本复核去重、回退和配对记录。最后一条等到训练尾段的无标签预测保存以后执行。

```bash
bash run.sh value_dayreceipts.py cal
bash run.sh value_dayinteraction.py cal
bash run.sh test_dayreceipts.py
bash run.sh test_dayinteraction.py
bash run.sh value_dayreceipts.py review
```

### 按重新提出的问题检验能拿到什么正文

查证稿中的字段由目录编号指定，正文检索只用模型写的自然语言。两者分开记录，不能用成功读到一个编号证明写词有效。对同一草稿分别只用题目、只用检索短句以及合并查询。此处不再自动在三者前面拼接原任务问题。两库都查，按同一最高相似度规则交付一个可查证的段落或完整摘要。若选来的是报告，会保留该原始文件内的上下文，最多 880 字符。只处理拟合段 B，A 位置不购买。实际效果待本阶段执行。包括前述配对检查，合计通过 1,347 项单元测试。

```bash
bash run.sh value_cluestory.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_cluestory.py encode --physical=0
bash run.sh value_cluestory.py search
bash run.sh value_cluestory.py inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_cluestory.py read --physical=0
bash run.sh test_cluestory.py
```

### 把更早一次提问得到的两份反馈分别交给下一次提问

预先约定 B 中教给 C1、C2 的信息。B 只使用 A 已经到期的自动查询学习正文读数。按时刻保留原始预测、第一次草稿及自动问题在相同扩充库中的正文回报、新草稿单看读数、单看正文和二者一起使用的回报。无新增信息时保持原预测。只有方向与声明相符的数值读数可以贡献，二者对最有可能的两个结局方向冲突则均不改变原概率，方向一致或只有一个有信号则相加，再限制对数位移。该合并规则所有任务共用。

对每个时点以不查不改的收益为零，记仅查正文、仅查读数、两者一起的概率收益为 W、M、C。正文记 (W+C−M)/2，读数记 (M+C−W)/2。相当于两种加入次序取平均，和始终等于实际联合收益 C。每次都保留原问题和初稿在当时相同扩充库上的回报供对照。没有把胜出的一边单独展示。

- 新的每个提问时点不看当日返回，按已有概率和日常摘要取两个相似的更早尝试，与早期的逐日检索相同。模型看到初稿、与其最接近的档案名称和已知可查的目录。反馈流程同时保留真实收益、仅看回执、在同任务内错配收益、无案例四组。错配不动问句和返回状态，在同一提案状态、同一组非零修正和冲突状态内整体移动得失。记录无法错配的单例。隐藏组即使省去回报，也仍看得到已学习的方向判定。无案例组保留初稿和目录。下单以后查到的是编号记录还是自然语言检索结果分别记账。
- 这一步更新的是可查阅的历史样例和策略，9B 的神经网络权重保持不变。先分析 B 再回放两个更晚的训练段。单纯提问更多或模型选择的编号存在，都不能直接说明能预测。新问题检验与已完成日期消融互相隔离。测试 1,350 项通过，列出待执行的命令以便复核。

```bash
bash run.sh value_cluecredit.py lock
bash run.sh value_clueteach.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clueteach.py main --physical=0
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_clueteach.py controls --physical=1
bash run.sh value_clueteach.py finish
bash run.sh test_clueteach.py
```

### 重放同一数据，检查究竟是判断方向错了，还是问题没变

锁定过的 57 组结果保持原样。以下只用训练拟合期，不把累计损失的变化当作 F1。收益指三种子平均的累计半 Brier 损失降低量。净改对指三个种子分别统计改对数减改错数，再取均值。

- 两个较晚的训练块共 1,098 个时点，含死亡率负对照。平均概率最大的类别与实际决策的多数票有 56 次不同。对相同的 13 个查询动作和既有阅读记录，分别按概率领先类、实际多数类、原决策相对最强对手的分差来判断方向，各自只用更早结果估计保留比例。自主全句的 211 次信号中，换后两种判据分别改变 10、15 次。累计收益从 +0.299 变成 +0.191、+0.194，净改对均为 −0.67。自动原题分别为 +1.003、+0.706、+0.711 和 +0.67、0、0。没有证据支持改用新判据。
- B 段 791 个可查询时点，465 个同时要求核对读数，322 个只查新闻，4 个重复两段未通过，主动放弃为 0。465 个全在三个天气任务，全部拿到值。原样读取收益 +1.325，净改对 −3.67。345 次方向相符的读数贡献 +1.522、−2.67。固定对象改量和固定服务与量改对象分别为 +1.218、+1.33 和 +1.203、0。无法说明写出的对象和量不可替代。
- 在相同 465 个名额上，复用截至上一次出现频率最高的量有 386 次相同，复用上次则有 344 次相同。第一次没有历史时沿用当前提案。高频方案和自动原题都得到 +0.966、−3.67。沿用初稿最接近的量，初稿不可用时回到自动原题，则为 +1.526、−1。主动选量与此相比为 −0.200、−2.67。
- B 段直接查新话题、直接查新词、二者合并各有 787 次取回。1,340 条不同读取提示中 704 条复用，新增 636 条。合并后有明确类别倾向的纽约 135、旧金山 131、休斯敦 154、流感阳性率 4。标普 114 份材料中 109 份被判无关、5 份方向不明，日经 114 份中分别为 113、1。只查选题的标普组仍有 4 份被判有方向，不能泛化成所有查法都无方向。此处是阅读模型的判断，需要结合文章内容复查。1,355 项测试通过。

```bash
bash run.sh value_daymargin.py fit
bash run.sh value_clueprior.py B
bash run.sh test_daymargin.py
bash run.sh test_clueprior.py
```

### 按照实际阅读内容检查交付问题

在 B 的 822 个时点中有 31 个负对照。按 A 已到期的自动返回拟合，同一 9B 的改写正文直接用时有 420 次改概率，累计收益 +0.446、净改对 +2.67。单独核对量为 +1.522、−2.67。联合时 132 次判断冲突需要保持原预测，实际 349 次改概率，累计 +2.772、净改对 +0.67，其中休斯敦贡献 +2.184 和 −0.33。原问题的自动正文为 +0.381、0，第一次提问正文为 +0.413、+3。联合多查一个量，不能直接拿这张表证明优势。对 791 条回执做错配时，有 781 条换了来源记录。收益本身可相同，不能把来源不同计成模型收到不同分数。

**专名检查。** 对两个部分同时点名的机构或地点查找其字面形式。只检查全大写缩写、连续大写开头的专名以及两段写出的名称和首字母对应。不使用词典，不以此删样本。日经 114 个提案里有 102 个同时写到 BOJ 和 Bank of Japan，在机构、标题和当次读到的正文中只出现其一就算命中。单用题目、单用词、合用分别仅 9、10、9 次。114 个合并查询中美联储理事会发文 36 份、日本央行 8 份。即便提案写明了对象，无约束的向量近邻可能返回其他央行的公告。相反，纽约 159 个重复写 NYC 的提案合用命中 76 份，但有方向的却有 122 份。缩写缺失与材料无关是两件事。对标普未检出两段通用的相同专名，不能用本项估计错配比例。

**在 C1、C2 上冻结要问的问题。** 每个可用时点保留真实回报、只有回执、错配回报和无案例时的完整检索。对前两组再分别只查话题、只查关键词，另做两组交叉拼接，只改变话题或只改变检索词。只要其中一方拒绝，交叉不产生请求，不补造另一方的查询。最终四格比较在共同可用时点执行，其他时点一律保留共同起点，按全部样本计分。另保留真实拒绝差异在内的全策略对照。读数查询与文本查询分别计费。

另将同一历史提问下新增新闻额外填补和挤掉旧材料分别入账，固定旧读者时未换材料的收益必须逐项相等。再拟合的收益单独列，不能归到当前文章。以下有部分步骤待运行，1,366 项单元测试通过。

```bash
bash run.sh value_clueanchor.py audit
bash run.sh value_wireeffect.py audit
bash run.sh value_cluetrial.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_cluetrial.py encode --physical=0
bash run.sh value_cluetrial.py search
bash run.sh value_cluetrial.py inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_cluetrial.py read --physical=0
bash run.sh test_clueanchor.py
bash run.sh test_wireeffect.py
bash run.sh test_cluetrial.py
```

### 给相同的一天、相同的查询种类和相同的读法定价

- 先检查学习材料是否真的不同。在 1,056 个后续提问里，两个相似旧案例只要一笔显示收益不同就记一次。按显示精度比较，真实与错配回报输入有 690 个不同，其中纽约 233、旧金山 224、休斯敦 233，其余任务均为 0。真实反馈有 651 个位置出现非零收益。两个市场和阳性率在 B 中所有用于展示的收益均为 0。更换旧记录的下标无法制造反馈信息。保留同一输入的样本，但不重复生成。
- 三个预设问题为原问题、原问题加常规摘要、原问题加两个竞争结果及规则。各自允许只读一篇、或读一篇且用同一个问题核对一个量，共六种自动动作。先用较早 B 拟合共同的采纳比例，再给 C1 决定查什么。给 C2 定价时允许再用已经到期的 C1。B 使用没有历史反馈的改写，C1 才有回报，二者不能当成相同训练条件。所有候选看到同一份提问截止时点和起始预测。在每个时点，完全相同的概率修正只给一份训练权重。统计支持不足时保持原预测。先用最终会采纳的幅度计算历史收益，再按原先的整体和相似状态收益决定查询或停止。旧金山在 B 得到两个为零的采纳比例，若按缩减之前定价，C1 有 116 个位置会出现明知不会采纳仍想订购的矛盾。现已在训练期预检排除。
- 用相同买入时点、相同读数额度和同一采纳比例替换为上述自动动作中历史报价最高的合格动作。没有正报价时为了完成配对，按早期实际增益排序。保留自动独立决策、未经学习的自动原题、强自动起点和常规原预测。读数、新闻、审核方向分别拿掉。遮住正文时在同一时钟下重读机构、标题和发布时刻，保留预测区间和任务规则，读数按原策略处理。另将所有增量清零，逐元素检查与起点相同。
- 训练回放全部为诊断。当前不能说明自进化搜索有稳定优势。先锁定 C1 订单，只使用较早结算的结果，不把 C1 收益用于 C1 自身决策，C2 同理。B 的回报和提供给 9B 的记录已逐条对齐。1,375 项测试通过。以下 C 阶段有待执行命令，订单和交付记录在各自文件中分别核对。实际查表同时执行所有对照，报告的在线费用按每条策略单独计，不能当成训练总费用。

```bash
bash run.sh value_clueactions.py B
bash run.sh value_clueplans.py C1
bash run.sh value_clueactions.py C1
bash run.sh value_clueplans.py C2
bash run.sh value_clueactions.py C2
bash run.sh value_clueheader.py inspect
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_clueheader.py read --physical=0
bash run.sh test_clueactions.py
bash run.sh test_clueplans.py
bash run.sh test_clueheader.py
```

### 配对检验和归因顺序

- 上一版日期提问 57 组已在原训练末段全部 1,071 个目标上生成三训练种子的预测。正文 1,912 条不同输入，去正文 1,193 条。七份文件按分配总数核验，不读这个阶段的答案。它们与下述回放没有共用收益。
- 本次 43 组在两个较晚的拟合块 C1 和 C2 提前锁定口径。每块分别给出原问题、摘要、区分类别、主动提问及无额外查找等结果。主要比较共九组。完整预订与固定常规、同一起点、自动独立决策、同日同额自动、同日仅给标题比较。另将所有可执行提案直接采用，分别与等额自动、仅替换文字而保留主动读数、隐藏回报、打乱回报作配对。后四组用原始有界位移，报告时不得等同于学习了搜前和读后两道决定的主策略。35 组其他比较只作诊断。
- 两个四格干预，一组保留主动核查量，另一组保留订单且屏蔽其全部数值作用。每组按隐藏题目和隐藏词、反馈题目和隐藏词、隐藏题目和反馈词、二者均有反馈的顺序排列。这里隐藏的是生成时的回报，不隐藏问句。每个主效应在另一因素的两种条件下取均值。交互为双差分。两组的三个效应作为六项校正。同一次变化若同时更换正文和读数，两个条件计数重叠，不能相加为独立证据。
- 预测全部保存后才调用正式汇总。回放中构造旧回报需要训练期到期结果，计算改判的代码不读训练末段、论文验证和论文测试结果。对比三训练种子的 F1 等权平均与逐任务指标，按相同日历的时间块配对，块长 8 为主，另算 4 和 16。多数表决的错误差异用精确 McNemar。保留所有分配目标，负对照保留原预测。合成测试包括主效应符号、相同材料、缺失与“已付费但不改”。1,380 项测试通过。下列步骤等待四组改写、检索和两次读取完成。

```bash
bash run.sh value_cluereplay.py freeze
bash run.sh value_cluegrade.py audit
bash run.sh test_cluereplay.py
bash run.sh test_cluegrade.py
```

### 按提问里反复出现的对象补录可追溯材料

在 B 中，自主提问两段同时写明 BOJ 和 Bank of Japan 的 102 个时点，原来只有 9 份所读文字提到任一名称。追溯全部合法候选，比只看第一篇多出两个可分开的因素。

[日本央行英文讲话目录](https://www.boj.or.jp/en/about/press/koen_2020/index.htm)、[议息会议纪要目录](https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2020/index.htm)和[意见摘要目录](https://www.boj.or.jp/en/mopo/mpmsche_minu/opinion_2020/index.htm)按年份登记发布。以 2020 年 12 月同一次会议为例，摘要和[会议纪要](https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2020/g201218.htm)的发布日不同，不能回填到开会当天。只抓主文件，图表附录和参考文献里的外链不当主文。2019–2021 三个年份的目录在所选日期内共列 132 份。使用目录发布日期与文件版次的较晚者再加 36 小时，这是保守的近似时钟，不能证明真实可下载的最早时刻。第一次提取通过 119 份，封面字间距恢复 11 份，一份仍无法按英文机构名确认，一份版次过晚。共收入讲话 86、纪要 23、摘要 21，2,169 页，提取 4,146,988 字符，分为 22,700 个可检索片段。保留原始文件及全文在本地，不保证图表或排版能由文本解析完全还原。

|102 次同一提问的候选范围|完全按旧窗口|沿用每个时点原放行条件，允许查询最近七日|
|---|---:|---:|
|原库中有该机构发布的文件|6|47|
|补录后有该机构发布的文件|27|76|
|原库的机构、标题、全文或时事摘要任一处出现名称|17|58|
|加入新正文以后任一处出现名称|37|81|

旧系统原部分先按任务已放行的档案取记录，再限定最近一天和预测跨度中较长者。时事摘要仍沿用原七日窗口。扩展老资料时只能从当时已经放行且可核验的原文中寻找，不能把已过期的预警重新放行。新资料与老资料受对应的时钟限制，不能按任务指定哪篇必读。全库某处有名字、第一份读物提到名字、能够预测第二天的方向分别统计。这张表只衡量可查范围。相对常规或自动的优势仍需在同一批提案与可用文章数下检验。

以下依次登记来源、提取、核验和查找候选。首步可加 --offline 在本地验证。单元测试 1,390 项通过。

```bash
bash run.sh value_meetingshelf.py collect
bash run.sh value_meetingtext.py extract
bash run.sh value_meetingverify.py recover
bash run.sh value_meetinggap.py audit
bash run.sh test_meetingshelf.py
bash run.sh test_meetingtext.py
bash run.sh test_meetingverify.py
bash run.sh test_meetinggap.py
```

### 对同一问题表做四份档案回放

一个提案由原方法发出之后保持不变。三个自动问题和各自主问题在同一时钟下分别得到四份候选池。仍然只给最相似的一段。四组依次为原始组合、仅补录、仅扩至七日、扩至七日并补录。保留第一份结果和余弦值，只在新增部分有更高分时替换，等分优先旧资料。已有检索片段和已阅读提示全部复用。加进来的旧资料仍须通过相同预测时点的来源许可、撤销或过期限制和正文核验，重复片段按最新合法版本保留。补录文件的候选按自身版次约束。阅读截取最多 880 字符。检索文字、相似度、候选条数、正文来源、是否付费和最终预测变化分别结算。

- 两个拟合阶段涉及额外旧档案 2,077 份，它们有 43,948 个片段，其中 5,313 个需要在此阶段追加向量索引。另有 73 份补录公告及时进入至少一个可查询时钟，共 12,546 个片段。向量数据库继续按内容去重。其余 57 份没有进入这批训练时钟，不能将 130 都算作可使用的新信息。
- 原有四种反馈输入不随资料库变动。固定原来的核对量、下单时点与读数模型，所有变化来自候选范围和实际交付。该对照检验新资料能否帮助既定提问，不能检验模型读到新经验后会怎样重新选题。1,397 项测试通过。以下为执行顺序。索引和阅读的完成需另核实。

```bash
bash run.sh value_meetingbook.py prepare
bash ../event_replay7/ready_gpu.sh 0 2
CUDA_VISIBLE_DEVICES=2 bash run.sh value_meetingbook.py encode --physical=0
bash run.sh value_meetingrank.py source
bash run.sh value_meetingrank.py cost
bash run.sh value_meetingread.py inspect source
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_meetingread.py read source --physical=1
bash run.sh value_meetingread.py inspect cost
bash ../event_replay7/ready_gpu.sh 1 3
CUDA_VISIBLE_DEVICES=3 bash run.sh value_meetingread.py read cost --physical=1
bash run.sh test_meetingbook.py
bash run.sh test_meetingrank.py
bash run.sh test_meetingread.py
```

### 固定订单以后，补库能否改变决策

四份档案各复用七种方式。主策略在查之前看历史收益，查之后按早期记录决定吸收幅度。对应自动方法沿用相同日历、同一篇文字和同一项读数的额度。在取消两层过滤的对照里，所有成立的自主提问分别配同量自动、仅替换文章、只看自主文字和只看自动文字。前两个方法 2 组，后五个方法 5 组，合计 28 组。加上常规预测和共同起点，共 30 组。每种方式在初始档案的概率、分类和额度必须与原先记录逐元素相同。任一备选档案不能改变没有换阅读输入的样本。缺失量、正文无法解释和主动保留都包含在分母。

- 预先给出九项比较。补录且扩窗后，逐项比较所有有效提案与自动、主策略与自动、仅换自主文章、仅用文字的自主与自动。比较三种方法（自主主策略、所有有效提案和对应自动）在档案一起改变前后的差值，再比较主策略与两个起点。
- 另外预先在这三种方法中分别计算仅改变档案、仅改变窗口的平均效应和二阶交互，一共九项。两组各自校正。主块长 8，附加 4、16。每种块长 20,000 次日历配对抽样。以七个任务等权宏 F1 为主，同时报告 AUROC、平衡准确率、κ、精确 McNemar 检验和匹配的改对改错。重用的训练日期只用于探索，新增材料对时间以外的泛化仍是未决问题。
- 1,403 项测试通过。下列命令在对应阶段的正文阅读完毕后执行。先核对早期训练段 B 的原读数和命中，再复核 C1、C2 的预测。
```bash
bash run.sh value_meetingfit.py early
bash run.sh value_meetingfit.py later
bash run.sh value_meetinggrade.py audit
```

### 实际扩大时事摘要库的独立作用

固定上一版日期提问和原判读。C1 和 C2 均属重复使用的训练期。原先有答案、被新增摘要替换和原先没答案、被补齐分开统计。下表报告每份原提问的可用位置，独立选择是否付费之前的候选回放。

|问题|阶段|原空缺被填|原有材料被替代|填补后或替代后给出直接方向|净改对变化|
|---|---|---:|---:|---:|---:|
|原先自拟完整问题|B|11|32|0|0|
|原任务问题|B|19|52|0|0|
|原先自拟完整问题|C1|19|24|0|0|
|原任务问题|C1|22|27|1|0|
|原先自拟完整问题|C2|30|38|0|0|
|原任务问题|C2|36|62|0|0|

C1 与 C2 的自拟问题，以上 111 个变动位置没有一个提供新的直接判断。B 的自拟问题原来有 8 个直接判断被挤掉，原先 7 次变更概率，去掉后累计半 Brier 收益变化约 +0.0036。这个微小收益来自撤销旧更新。新摘要覆盖更多，但没有证据说明其内容提升了分类。扩展后重新估计读数模型的效应另存，不归给单份材料。不得把表中 B 与 C 当成完全相同的作者。

### 实际送给提问者的经验，及其对应预测期

先于 C1、C2 的读后归因检查。1,056 个有资格主动提问的时点，各有四组，共 4,224 个生成位置。真实回报加隐藏回报 2,112 次，打乱回报加去案例 1,746 次，另外 366 次完全相同复用。共运行 3,858 次。通用生成器日志里的旧双段格式统计不适用于三段或停止输出，正式统计使用本次生成前固定的判读规则，按原文散列与样本索引核验。

|问句策略|选择新闻及一个量|仅新闻|明确停止|未通过|
|---|---:|---:|---:|---:|
|较早真实回报|249|806|0|1|
|隐藏回报|438|618|0|0|
|相似状态中打乱回报|262|793|0|1|
|无案例|638|410|0|8|

真实和隐藏策略之间有 1,055 次都能执行，336 次题目不同、436 次搜索词不同、477 次至少一处不同。按正文来源及片段编号比较，232 次交付不同，不等于 232 次概率改变。两者都要求查量的 244 次里，7 次量的编号不同，8 次所报方向不同。在共同能执行的 1,055 次真实和打乱策略之间，241 次题目或短句变化，122 次换片段。强制汇报所有时点，只有其中的决策被接受才计入上线预算。不能将外部程序拒单称为语言模型主动停止。

天气 699 次提问的 1,398 个旧例中，595 个例子的目标起点到截止点的间隔不匹配。435 次有至少一例错配，160 次两例都错配。六个可用任务取例时都只用截止前已经结算的记录，错配属于预测问题的分布变化。标普、日经和流感阳性率共 357 次，两例的自主联合概率收益都为零。错配收益不能凭空造出训练信号。

以纽约为例，较早 B 段当即起算的 99 次与隔天起算的 76 次，联合累计半 Brier 收益分别为 −0.015 和 +0.524。C1 全部当即起算。提前量对齐后，C1 的 116 次自主订单全部变为放弃。C1 其他任务原本均未接受自主订单。为区分这一步的证据，原订单不改，单独比较成交前的定价和读后的采纳幅度。两者各用全部较早历史或者仅同提前量历史，得到四组。没有同类历史就拒绝。若全部历史都同类，无需重新估计，直接复用原订单。此分析只改变教给程序的记录，不改变教给 9B 的示例，不能凭此推断重新生成问题的效应。

拟合期将逐步锁定 C1、C2 订单和 26 组预测。主比较为完全对齐的自主策略分别与常规、共同起点、不对齐自主、对齐后同额自动、自动独立决策和仅标题版对比，另有对齐后执行所有提案与自动对应方式。两个独立决策方法各自拆分报价与采纳幅度的变化。主比较按七项校正，四格干预按六项校正。首个冻结过程中遇到相同历史经数组筛选后内积约 2.78×10⁻¹⁷ 的差异，已让相同历史直接复用旧订单，并逐项核对先前保存文件。1,410 项测试通过。
```bash
bash run.sh value_clueexposure.py audit
bash run.sh value_casegap.py C1
bash run.sh value_casegap.py C2
bash run.sh value_caseimpact.py freeze
bash run.sh value_caseimpact.py audit
```
