# 训练智能体决定该查什么新闻

**已冻结的主比较。** 在原训练期 114 个旧拟合时点，持续学习新闻查询的七任务等权宏 F1 为 **54.348%**。比普通自动检索高 **2.370 个百分点**，比历史反馈自动检索高 **2.174 个百分点**，比固定常规背景低 **1.981 个百分点**。同样用训练后的模型写搜索词时，再让它选择主题仅增加 **0.047 个百分点**，95% 配对区间 [−3.910, +2.192]。这些结果说明提问方式影响预测，尚未证明自主选题有独立净收益。没有评估原论文测试答案。

## 怎样理解这次迭代

主比较覆盖后段 114 个训练时点，按任务先后训练，但跨任务共享的权重可能接触相对较晚年份的历史。它只能说明在这次训练期回看中出现了什么。主方案相对自动的 95% 时间块区间为 [+0.726, +4.113] 个百分点，较短块的校正区间跨零。较早预检曾通过的纽约任务中，主方案 75.67%，自动 78.07%。七项等权的正贡献来自未通过预检的任务。主方案相对固定背景的区间为 [−5.579, +2.558]。原论文的 1,782 个测试答案保持封存。

后续检查要求其他任务的训练反馈也在当前请求前严格到期。只用原训练期较早的两段，每段 107 个时点。第一段的基础预测器预检没有任务同时符合全部资格，所以统一问题的训练信号只来自已发布资料。下表对应第二段，七任务等权核验率衡量材料能否给预测问题提供有引文的回答，不能解释成 F1。每组 321 次分配对应 107 个时点和 3 个训练种子，自动与未训练的确定性生成只做一次。

| 查询方案 | 主动提出查询的次数 | 核验率 | 引文未在本方法更早阅读的片段中出现 |
|---|---:|---:|---:|
| 普通自动 | 0 | 50.00% | 43.69% |
| 同提示未训练 | 189 | 39.17% | 32.50% |
| 打乱训练偏好方向 | 10 | 50.95% | 44.01% |
| 直接学习相对自动的得失 | 21 | 50.63% | 43.06% |
| 从训练奖励排除已读引文 | 5 | 50.00% | 43.69% |
| 随机改动同数量的训练反馈 | 6 | 50.00% | 43.69% |

未修正的真实组相对自动核验率高 0.63 个百分点，95% 时间块区间 [−0.63, +1.90]。3 次独有都引用早先已经读过的同一条就业数据，另漏掉 1 次自动能找到的回答。扣除双方已读的原话，差值为 −0.63 个百分点。已读检查是事后诊断。第一段 321 次历史比较有 9 次反馈因此改变。重新训练后，316 次明确沿用自动查询，5 次自主请求和自动请求均通过核验，没有格式错误、停止和缺失。相对自动和随机改动，两种核验指标的差值均为零。

对最后一轮 16 种处理方式，只用纽约 24 个训练时点已缓存的概率，根据同一时点、训练种子、文章和正文片段匹配。真实修正与随机修正的 72 个分类一一相同，和自动查询相比各改变一个种子的一次分类，24 个多数票全部一致。没有为这一步追加预测、查阅答案或重新计算 F1。历史检查给出了可复现的失败原因，尚不能证明自主搜索具有独立预测优势。

## 复现入口

从项目根目录运行以下检查。源码检查只依赖 Python 标准库。完整导入需要项目运行环境和已有训练索引。

```bash
ex="$PWD/experiments/time_series_multimodal_tta/src/ttca_decoder/event_evolve7"
parent="$ex/../event_delta7/run.sh"
python3 "$ex/news_entry.py" --source-check
bash "$parent" "$ex/news_entry.py" --imports
```

版本库保留算法、启动器、依赖和任务配置。训练归档、模型、正文、向量、逐例预测和答案均未随代码上传。历史索引位于 `experiments/time_series_multimodal_tta/runs_timecap_ttca/timecap_event_search7_qwen35_9b_h64_b2_tok48_s2022-26` 下，完整导入需 `preflight.csv` 和 `value/<任务>.json` 七份划分元数据。运行入口在旧版实现目录缺失时会使用本分支中同版本的三个源文件。不会自动下载模型或改写已有训练文件。历史复现还依赖已冻结的常规背景、各轮先验预测、按日期保存的资料和本地 9B，只有源码时不能生成原始分数。

实验相对路径包括 `preference_design.json`、`base/complete.json`、`base/preflight.csv`、`news/directory.csv` 与 `news/coverage_confirmed.csv`。

## 学的是什么

同一个历史状态可以有几个值得查的问题。智能体输出自己写的主题和搜索词，按当前时点的可用材料执行。生成模型在更早的已知结果中学习，正式比较时不能看到本次检索的预测得失。没有按数据集指定固定查询动作。常规背景的两项输入、检索器、阅读器、预测模型和已有权重固定。跨任务共享一组提问参数，地点、数据格式与可用时钟在资料接入时核对。

1. `news_setup.py` 从旧方案纯拟合位置建立顺序实验。以原训练期早期支持与原策略拟合位置为界。每项取原策略早期拟合长度 n，保留 3n 个早期训练位置、n 个开发位置和 n 个后续位置。训练位置按同样长度分成历史支持、第一轮、第二轮。前四段各移除最后一个位置，另有更大的自然空档。最早的更短前缀只提供历史。训练与开发之间不做交叉折叠。此前的评估结果、原论文测试答案不进入本轮反馈。
2. `news_download.py`、`news_editions.py` 与 `news_health.py` 从公开资料获取出版物，`news_corpus.py` 将已知机构通报、记者报道、气象记录与实测值放入同一时间索引。没有在当前网页上检索历史问题。完整正文保存在研究缓存，按原文连续 384 个词元、重叠 48 个词元建立索引。下载失败、修订时间太晚和没有可靠版本的资料均有记录。`news_print.py` 用 CDC 原刊与独立索引同时确认刊发日，印刷文件的生成和修改不得晚于刊发日。确认版本另存。该补充仅涉及后续日期。
3. `news_writer.py` 给 9B 相同的历史摘要、常规输入名称、可用时钟及近期标题。有可用先验时也展示当前概率。输出主题、分隔符和自由搜索词，或停止。探索期首问后继续提出其他可能影响判断的主题，后续两个问题可以看到此前提出的方向。三个问题均在打开材料和揭示结果前提出。
4. `news_vectors.py` 和 `news_proof.py` 使用本地 Qwen3-Embedding-0.6B，复用上游完全相同的向量。`news_rank.py` 为问题计算语义相似度、正文词项匹配及时间新近性。实际返回一条材料和一个片段。整条记录的描述和最佳正文片段各占语义项一半，词项和衰减沿用 0.2 与 0.04。使用同一查询挑选原文片段，送入阅读器的正文最多 1,700 个字符。普通自动使用预测问题与摘要。
5. `news_reader.py` 分开读取研究问题是否得到回答和新闻对预测的影响。预测器只接收历史、先验和选出的证据，不能靠搜索词直接改判。检查器还会尝试摘录原话。要求至少 4 个空格分隔的词可在正文同一连续片段中找到。逐字一致是可追溯性检查，不能保证逻辑上确实回答。正文判断和摘录仍由同一 9B 作出。
6. `retrieval_credit.py` 为同一时点、不同实际命中构造较好与较差的完整查询对。相同文档或相同内容不参与配对。原文支持分数等于逐字成功标记乘模型判断直接回答的概率。预测反馈只来自在既有及当前独立开发检查中通过的任务，等于三个先验训练种子的平均布里尔损失减少量。若所有可比方向都造成损害，可以把放弃与最差方向配对。预测损失和原文支持各自形成偏好，不相互代替。
7. `query_lora.py` 和 `retrieval_train.py` 对完整的主题、搜索词及终止符计算逐词平均对数概率。训练只对最后一个前馈层的下投影叠加秩 8 的低秩更新，在残差相加后、最终归一化前施加，缓存冻结的投影输入和残差。对候选 q 记 δ(q) 为当前参数与原 9B 的平均对数概率差。目标为 `−log σ(2[δ(较好)−δ(较差)]) − 0.1 log p(较好)`，后一项同样取逐词平均。用 AdamW，学习率 0.0002，批大小 2，训练 3 遍，梯度上限 1。固定训练种子 2022、2024、2026，解码种子 2026，温度 0，top_p 为 1，最大输出 48 个词元。查询更新在生成时启用，读取器没有这个更新。保存每个种子的末次权重与校验值。
8. `retrieval_infer.py` 从第一轮按预测得失更新过的 9B 产生下一轮新问题。持续探索用此问题与两个原有备选比较，离线对照用原模型的首问与相同两个备选比较。两组均使用第一轮同一组参数初始化。原文支持、只将一半得失偏好方向翻转的干预及对应的正常得失对照保留，评估时都只需一个搜索请求。训练期的多次阅读需要额外算力。不同组有效偏好数可以不同。

## 选题、措辞和训练反馈

- `preference_transfer.py` 在第二轮未更新提问权重的条件下，用第一轮的三个检查点和原始 9B 对**同一批第二轮旧策略问题对**做似然诊断。实现复用第二轮训练时缓存的最后一层输入。只读取第一轮更新参数。排序改变和绝对排序正确分开报告，完整提问与主题前缀也分开。候选来自既有的三次探索，属于训练期诊断，不能替代后续时点的实际检索。
- `priority_news.py` 只改第二轮训练时如何处理反馈冲突。对原文支持较好的一条，如果三个种子的布里尔损失改善量都严格小于同一对的另一条，交换这一对的偏好方向。第一轮检查点、第二轮探索、配对条目、遍数和随机次序都相同。其余任务没有被允许用结果改变偏好。
- `topic_factor.py` 将生成拆在第一个竖线后。复用该时点原始模型或训练模型已经生成的前缀，其余词由另一模型在此条件下续写。相同前缀直接用已有结果。没有分隔符时，包括停止和错误，沿用前缀模型的原始输出。模型不能获得另一条搜索结果。前缀和续写合计最多 48 词元。前缀按保存的字符串重新分词，分界处可能与一次性解码有微小差别。选题会自然改变后续搜索词，解释为改变选题策略的总效应。
- `topic_read.py` 为上述三个附加方案各分配一次检索。只执行新出现的预测提示。同主方案一样，预测器看不到检索词，也不以摘录通过为前提。已完成的相同提示逐条复用。主实验的摘录和回答判别用于另行登记的诊断组。
- `topic_compare.py` 只在同一次读取原训练期指定位置时读入答案。主实验五个参照方案与补充方案共用同一批配对时间块和原有统计。附加的四个条件对照、一个训练对照另成五项比较，报告分别校正的区间。三项因子统计是等权任务 F1 的配对差。主效应分别平均另一因子两种状态下的差，交互是整组减去仅主题、仅措辞，再加未训练组。这些都不能当作另一批样本的重复验证。

## 数据边界

### 由提问发现资料缺口

第二轮训练记录另有一项资料诊断，不修改上述锁定的比较。`news_backfill.py` 把模型实际生成的搜索词与人工核实过的三种官方出版物说明匹配，只下载当时存在相关请求的公开原件。搜索词不会发给外部网站。`backfill_corpus.py` 比较刊发日和 PDF 创建、修改时间，取较晚日期再预留 36 小时，并将已保存的每期周报恢复成单独的正文。合并两个时点的结构化摘要不会冒充原刊。正文逐字重复时去重。单日内能看到同样材料的自动和自主检索使用同一扩充库。

在独立目录里用 `backfill_rank.py` 回放 107 个旧训练时点。先检查扩库前能否精确重现 749 条分配，再核对扩库后发布时钟、检索文档和片段变化。新增出版物是从训练问题中发现的资料缺口，属于训练期诊断。正式比较的原始问句、已选资料和模型不受影响。

### 时间顺序和外推范围

七项任务在各自日历内先后划分。原有训练记录的日期范围不同，跨任务共享权重没有全局单一日历截止日。后续段的背景直接复用前人已拟合的较强预测器，不能将这里的结果视作跨领域实时上线测试。新研究没有打开任何原论文测试标签。早期、后续数据都出自曾使用过的训练位置。开发期预检和历史资格同时通过的只有纽约降雨，后者的真实预测效果才可指导提问偏好。其余任务在没有结果监督的前提下提供查证信号，预测表现只作负对照。健康两个任务在后段仅有 3 和 4 个时点。

## 冻结结果与核对方法

| 后段条件 | 七任务等权宏 F1 (%) | 解释 |
|---|---:|---|
| 保留常规背景 | 56.330 ± 1.980 | 只去掉新增外部事件 |
| 同预算普通自动检索 | 51.978 ± 2.875 | 问题与历史摘要 |
| 历史反馈自动检索 | 52.174 ± 2.587 | 引用更早的反馈 |
| 未训练提问 | 51.730 ± 2.825 | 原始 9B |
| 只更新选题 | 52.931 ± 2.855 | 原模型续写搜索词 |
| 只更新措辞 | 54.301 ± 4.746 | 原模型确定主题 |
| 只学原文支持 | 51.723 ± 2.859 | 没有得失偏好 |
| 离线学习 | 53.822 ± 2.472 | 不用新权重替换第二轮首问 |
| 训练选题与措辞并继续探索 | 54.348 ± 3.084 | 预先登记的主方案 |
| 上一行只给标题和元数据 | 55.883 ± 0.662 | 遮蔽正文 |
| 上述主方案仅在直接回答且有连续引文时修正 | 56.336 ± 2.018 | 核验后的诊断组 |

三个训练种子均超过普通自动且均低于原背景。相对普通自动的配对区间为 [+0.726, +4.113] 个百分点，校正后 [+0.073, +5.723]，块长改为 4 时校正区间跨零。按三种子投票纠正 2 次、改错 2 次，精确 p 为 1。相对背景的校正区间为 [−7.388, +4.814]。仅纽约通过基础能力预检，主方案比该任务自动检索低 2.40 个百分点。受限于历史样本的使用情况和负对照，不能声称架构有稳定增益。

执行 `run_topic_control body_value.py` 从既有消融记录核对正文作用，再使用 `--verify` 检查签名。相比只保留标题和元数据，加入原文片段后 14 个时点的多数票改变，3 次改对、10 次改错、1 次仍错。详细统计位于本地 `search_attribution/text_audit/`。正式主方案总计 342 次分配，停止 65 次，格式错误和缺失均为零，75 次原概率不变。另有单列的 107 个开发位置，均属原训练期，两个时段不合并。

## 复现与核验

依赖沿用 [环境文件](requirements.txt) 和项目本地 9B、嵌入模型以及历史资料缓存。主输出位于`experiments/time_series_multimodal_tta/runs_timecap_ttca/timecap_event_evolve7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26`。在项目根目录执行。完成后只需以下只读核验，无需重新评分。

```bash
ex="$PWD/experiments/time_series_multimodal_tta/src/ttca_decoder/event_evolve7"
parent="$ex/../event_delta7/run.sh"
bash "$parent" "$ex/news_entry.py" retrieval_result.py verify
bash "$parent" "$ex/news_entry.py" topic_compare.py verify
bash "$parent" "$ex/news_entry.py" preference_transfer.py verify
```

以下为本次从空输出开始的顺序记录，仅供复现实验。不要在已有封存目录执行数据生成或评分。历史下载受页面版本、权限及限流影响，应保留带校验的原始抓取缓存。每个 GPU 步骤开始前检查 `nvidia-smi` 的型号、占用和进程。示例只使用空闲物理 1 号 3090，由启动器映射到逻辑 3。物理 0 号 3090 对应逻辑 2。没有空闲 3090 就暂停，绝不切换到 4090。推理批次按提示长度分组，最多 4，训练批次为 2。以下代码使用上面定义的路径。

```bash
set -euo pipefail
run_news_method() { bash "$parent" "$ex/news_entry.py" "$@"; }
run_topic_control() { bash "$parent" "$ex/news_entry.py" "$@"; }
card=1
run_news_method news_setup.py
run_news_method passage_audit.py
run_news_method news_download.py
run_news_method news_editions.py
run_news_method news_health.py
run_news_method news_corpus.py
run_news_method news_print.py
run_news_method news_vectors.py archive --physical="$card"
run_news_method news_proof.py --physical="$card"
run_news_method news_rank.py
for phase in first second; do
  run_news_method news_writer.py "$phase" --physical="$card"
done
run_news_method retrieval_train.py design
for phase in first second; do
  if [[ "$phase" == second ]]; then
    run_news_method retrieval_infer.py second impact --physical="$card"
    run_news_method retrieval_infer.py second assemble
    run_topic_control priority_news.py pre
    run_topic_control preference_transfer.py design
  fi
  run_news_method news_vectors.py "$phase" --physical="$card"
  run_news_method news_reader.py "$phase" prepare
  run_news_method news_reader.py "$phase" score --physical="$card"
  run_news_method news_reader.py "$phase" quote --physical="$card"
  run_news_method news_reader.py "$phase" check
  run_news_method retrieval_credit.py "$phase"
  run_news_method retrieval_train.py "$phase" --physical="$card"
done
run_topic_control evolution_audit.py
run_news_method retrieval_result.py dry
run_topic_control topic_preflight.py
run_topic_control topic_compare.py dry
run_news_method retrieval_result.py lock
run_topic_control topic_factor.py design
run_topic_control priority_news.py fit --physical="$card"
run_topic_control preference_transfer.py probe --physical="$card"
for phase in practice later; do
  run_news_method retrieval_infer.py "$phase" base --physical="$card"
  run_news_method retrieval_infer.py "$phase" impact --physical="$card"
  if [[ "$phase" == later ]]; then
    for policy in support placebo offline; do
      run_news_method retrieval_infer.py later "$policy" --physical="$card"
    done
  fi
  run_news_method retrieval_infer.py "$phase" assemble
  run_news_method news_vectors.py "$phase" --physical="$card"
  run_news_method news_reader.py "$phase" prepare
  run_news_method news_reader.py "$phase" score --physical="$card"
  run_news_method news_reader.py "$phase" quote --physical="$card"
  run_news_method news_reader.py "$phase" check
done
run_topic_control priority_news.py generate --physical="$card"
run_topic_control topic_factor.py topic --physical="$card"
run_topic_control topic_factor.py terms --physical="$card"
run_topic_control topic_read.py vectors --physical="$card"
run_topic_control topic_read.py prepare
run_topic_control topic_read.py preview
run_topic_control topic_read.py forecast --physical="$card"
run_news_method retrieval_result.py freeze
run_topic_control topic_read.py freeze
run_news_method retrieval_result.py simulate
run_topic_control topic_compare.py simulate
run_topic_control topic_compare.py assess
run_topic_control search_attribution.py
run_topic_control news_tables.py
```

仅 `topic_compare.py assess` 进行一次联合评分。最后两行只读取已保存的结果，输出逐种子差异解释和 `ablation.md`。阶段文件和问题缓存按哈希核对。若运行中断，先核对完成标记和已有日志，复用已写入的批次。不要删除已签名的登记或评分文件。

## 补充原文能否改变训练信号

这是单独的第二轮训练诊断。问题来自 9B 在该轮实际生成的记录，资料由研究者核实发布日期和版本。新增候选包括对外贸易、就业、贸易壁垒原文与历史周报，保守可用时点取公布日期和文档日期中较晚的一天，再加 36 小时。周报沿用已有发布时间核验。先从同一份向量库复制私有索引，复算旧库检索，核对全部 749 次分配的文档与片段不变，再加入可见材料。每次最多返回一篇。候选集合变化也可能使旧文档之间的顺序改变，所以另列实际切换数与新增文档命中数。

私有索引仅在主库写入结束、第二轮阅读与额外查询向量都已完成后创建。使用同一 9B 在原缓存以外补算回答判断和引文。只按正文可核验性重新配对，不读结果标签，不替换主实验资料或模型。以下命令沿用前文路径和用卡检查。

```bash
run_topic_control news_backfill.py
run_topic_control backfill_corpus.py
run_topic_control backfill_rank.py vectors --physical="$card"
run_topic_control backfill_rank.py prepare
run_topic_control backfill_read.py plan
run_topic_control backfill_read.py run --physical="$card"
run_topic_control backfill_read.py audit
run_topic_control backfill_read.py verify
```

在 `training_backfill/by_question.csv` 查看每种提问方式前后能直接回答且有逐字引文的数量，分母含停止与失败。在 `training_backfill/diagnostic.json` 查看各任务及偏好对的变化。该诊断不能用于推断预测 F1。

## 训练时纠正碰巧搜对的提问

第一轮反馈中的一部分问题虽然赢了同一时点的比较，搜回的材料却未必回答了它。用 `learn_reask.py` 固定全部 95 对监督、负例、训练种子与目标，仅尝试替换缺乏直接原文支持的较好问题。停止样本不改。两个训练对照都看到旧问题和当时的状态，一组额外看到当时已经发布的原文。改写时不展示结果标签。

改写必须用原排序自己找回同一文档的同一片段，有直接回答及可逐字核实的引文，原文支持分数严格提高，不能增加数字或与负例相同。否则原样保留。后续拟合复用旧特征，只计算新提问的特征，无变化的训练组直接复用原权重及生成。第二轮 107 个训练时点推理时不提供改写材料。比较全部分配的可核验回答率，不拿它代替预测准确率。只用原库，有独立的向量副本。该诊断与补充正文互相隔离。

```bash
run_topic_control learn_reask.py design
run_topic_control learn_reask.py drafts --physical="$card"
run_topic_control reask_replay.py first vectors --physical="$card"
run_topic_control reask_replay.py first assign
run_topic_control reask_replay.py first judge --physical="$card"
run_topic_control reask_replay.py first pairs
run_topic_control lesson_fit.py plan
if python3 -c 'import sys,json
p=json.load(open(sys.argv[1]))["spec"]
sys.exit(0 if set(p["owners"].values())=={"impact"} else 1)' \
  "$ex/../../../runs_timecap_ttca/timecap_event_evolve7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26/query_lessons/adapter_input.json"
then
  run_topic_control lesson_fit.py fit
  run_topic_control lesson_fit.py generate
else
  run_topic_control lesson_fit.py fit --physical="$card"
  run_topic_control lesson_fit.py generate --physical="$card"
  run_topic_control reask_replay.py second vectors --physical="$card"
  run_topic_control reask_replay.py second assign
  run_topic_control reask_replay.py second judge --physical="$card"
fi
run_topic_control lesson_fit.py verify
```

本次 26 个不同的待纠正问题共影响 29 对。看原文和盲改写各得到 3 条可验证回答，但这 6 条都换了材料。两组实际替换均为 0。第二轮的 642 个位置逐条核对原模型、问题键和答案后复用。不会把未发生的训练更新记作两次独立试验。补充正文按原问题回放时，自主检索可核验回答由 124/321 增至 126/321，自动检索维持 67/107。分子使用样本合计，包含停止与无效输出。这些数值衡量的是问答和原文的一致性。

训练诊断阶段运行 `run_topic_control lesson_audit.py`，以后只运行 `run_topic_control lesson_audit.py --verify`。在 `query_lessons/rates.csv` 核对七任务等权、按样本汇总和逐种子计数。`pairs.csv` 保存配对时间块描述区间，以 8 个时点为主，4 和 16 为敏感性检查。确切检验比较每个种子的成功与失败变化，还列出每个时点三种子多数的汇总。没有对多重比较校正，也没有把重复的自动检索计成三个独立样本。两个训练段都参与过此前研究，只能说明训练机制。

## 让更新后的历史报道改变提问训练

`wire_editions.py` 使用已有的 [IEM 公告归档](https://mesonet.agron.iastate.edu/nws/text.php) 中 2012 年三个发布机构的分区原文。需要本地 `timecap_origin7_zfp_emb06_d64_lr-1e4_bs16_s2022-26/zones` 中 10 月 1 日、11 月 15 日起的共 6 份压缩包和校验清单。按历史地区编码和当地地名定位完整段落，文件时刻、报头和当地印刷时钟一致后再延迟 30 分钟。取 12 小时内、当地日期相同且带当晚段落的最近版本。[产品清除时刻](https://www.weather.gov/media/directives/010_pdfs/pd01017002curr.pdf)只约束资料是否仍可供检索，不用来替代预报有效期。

- 在原库、只追加同一晚段落确有改动的版本、追加所有合格版本这三种条件下比较。文字改动可以是气温或风向，不能一概称为降水变化或正式更正。过去一版仅用于核验有无变化，阅读器仍只读新版的一段。没有逐任务特判的搜索、训练或预测逻辑。
- 第一轮回放同一组三个问题。只对有改动的材料重算训练信用。原有 95 个偏好位置保持样本及目标，能形成新配对时采用新配对，否则保留旧配对。没有变化时复用权重。9B 生成时只能看原先的时点信息。第一次学习可以影响下一轮查什么，下一轮回答不会改动本轮训练。
- 第二轮仍是已用过的训练段。对所有 107 个时点保存判断与连续引文。仅在预检允许的任务记录训练概率损失。与正式冻结比较的输入和预测隔离。时点按共同日历成块配对，块长 8、4、16，重抽样 20,000 次。

```bash
run_topic_control wire_editions.py
run_topic_control edition_replay.py design
run_topic_control edition_replay.py wire --physical="$card"
for stage in first second; do
  run_topic_control edition_replay.py "$stage" prepare
  run_topic_control edition_replay.py "$stage" judge --physical="$card"
done
run_topic_control edition_fit.py pairs
run_topic_control edition_fit.py fit --physical="$card"
run_topic_control edition_fit.py generate --physical="$card"
run_topic_control edition_replay.py rewrites --physical="$card"
run_topic_control edition_replay.py refit prepare
run_topic_control edition_replay.py refit judge --physical="$card"
run_topic_control edition_fit.py verify
```

补充实验的训练统计模块为 `edition_report.py`。用 `dry` 做模拟检查，再用 `freeze` 绑定 107 个时点、4 个提问策略、3 种资料条件和 3 个训练种子。完成后运行 `report`，以后的检查只用 `verify`。训练得失优先按时点、文档和片段复用原记录。对于此前未读过的材料，仅使用已获资格的训练任务。未通过预检的任务不分配预测奖励。统计中的 `value` 为相对固定常规背景的半布里尔损失减少量，较大更好。确切检验只用于能否给出有逐字支持的回答。所有对照都是训练诊断，不能据此推断外部测试结果。

## 智能体怎样从检索结果中选出值得读的文章

`open_reports.py` 和 `choice_reader.py` 在原问题、更新版资料库及正文预算都不变时，允许智能体决定打开哪条返回结果，或者放弃。自由生成的问题不受固定新闻主题限制。结果由当前时点的实际检索产生。为用单个字母表示选文，最多展示前 25 条的标题、可用时间及资料类型，另有放弃选项。按时点固定种子打乱，隐藏原始名次。正文不会出现在选择提示中。系统只打开最后选中的一篇的一个片段。预测器看不到提问和排序分数。没有产生合法问题的时点也在分母中。

普通自动、未训练首问、原训练首问、按历史版次更新的首问使用相同标题选择规则。第一轮按原先三个探索问题加普通自动检索，同一问题分别查看默认首篇和原始模型选择。预读标题需要多一次 9B 判断，不能称为计算成本相同。此前已经存在[单词元重排](https://arxiv.org/abs/2406.15657)和[下游反馈训练重排器](https://arxiv.org/abs/2604.02091)，本实验检查的是历史预测得失能否帮助时序智能体做出更有用的决定。

```bash
run_topic_control open_reports.py register
for stage in first second; do
  run_topic_control open_reports.py "$stage" --physical="$card"
  run_topic_control choice_reader.py "$stage" prepare
  run_topic_control choice_reader.py "$stage" both --physical="$card"
  run_topic_control choice_reader.py "$stage" check
done
```

训练只从第一段取偏好。对同一提问，若智能体选中的结果与原首条不同，比较直接回答概率与引文能否核实。此前通过双重预检的任务改用相对同一基础预测的半布里尔损失减少量。相同动作、平局和重复提示不提供新训练对。对正、负字母共用相同输入状态，只拟合动作的第一个词元。独立训练的选择参数不修改提问或最终阅读器。

```bash
run_topic_control choice_train.py probe
run_topic_control choice_train.py plan
run_topic_control choice_train.py fit --physical="$card"
run_topic_control choice_train.py check
for seed in 2022 2024 2026; do
  run_topic_control open_reports.py second --seed "$seed" --physical="$card"
done
run_topic_control choice_reader.py trained prepare
run_topic_control choice_reader.py trained both --physical="$card"
run_topic_control choice_reader.py trained check
```

用 `choice_report.py` 核对训练中的选文价值。先对模拟输入测试，再在读取新预测的训练得失前保存选文和概率。第二轮所有时点按提问者、选择者、种子和样本标识配对，4 种提问分别搭配直接读首篇、原模型选文和训练后选文。旧首篇的 36 行统计必须完全复现。报告会区分没有新资料与预测概率精确不变。后者只在允许使用预测反馈的任务上计算。仅作机制诊断。

```bash
run_topic_control choice_report.py dry
run_topic_control choice_report.py freeze
run_topic_control choice_report.py report
run_topic_control choice_report.py verify
```

在 `search_result_choice/metrics.csv` 查看各任务、七项等权和样本合计。配对区间来自 `paired.csv`，`outcomes.csv` 逐例记录原文选择和改变，`mismatch.csv` 核对哪些含预报等词的请求从过去观察转向当期新版。该词表仅用来诊断，不参与提问和训练。

### 只改变候选的显示顺序

`choice_position.py` 只处理第二训练段。把每个非空列表向左平移一半，奇数时向下取整，连跳过也换位置。每个候选仍有一样的可见字段。先按资料标识对齐前后选择，再分别检查是否选同一条、同一显示文本和同一字母。报告每种提问策略在两个选文模型下的一致率差值，三个训练种子按同一时点配对。没有检索请求的分配单列，不当成自动一致。两次都跳过算作相同决定。此步骤不读取预测答案，也不改动问题和正文缓存。

```bash
run_topic_control choice_position.py dry
run_topic_control choice_position.py register
run_topic_control choice_position.py shift --physical="$card"
for seed in 2022 2024 2026; do
  run_topic_control choice_position.py shift --seed "$seed" --physical="$card"
done
run_topic_control choice_position.py report
run_topic_control choice_position.py verify
```

`search_result_choice/position/positions.csv` 保留每次分配，`paired.csv` 用同一日历时间块重抽样给出一致性变化的描述区间。

## 哪些新闻问题值得让下一轮智能体学习

先固定 `training_editions` 第一训练段 95 对提问文本。每个问题都有两种检索回报，一种读排序首条，一种由未训练的 9B 看同一批候选的标题后选一篇或放弃。对同一对提问，按原先目标分别计算优劣。原文目标取直接回答概率乘以引文能否核实，预测目标用同一常规背景下的半布里尔损失减少量。停止的预测价值为 0。两次都严格偏好同一条提问才保留。这个规则只作用于训练阶段。

同时按任务和反馈目标分层，不看第二轮结果，在各层随机抽相同数量的旧样本。对照抽样种子固定，三次训练共享一次抽样。所有模型仍用相同提问模板、训练顺序、训练种子、优化参数、第二轮新闻目录、排序和冻结的 9B 阅读器。训练好的模型只提一个问题，最多读取一篇的一个片段。复用四个已有对照和完全相同的问答缓存。新问题向量写入单独的索引。常规背景无额外阅读，其预测损失减少量按定义为 0。

```bash
run_topic_control question_stability.py dry
run_topic_control question_stability.py design
run_topic_control question_stability.py fit --physical="$card"
run_topic_control question_stability.py check
for subset in consistent matched; do
  run_topic_control question_stability.py "$subset" --physical="$card"
done
run_topic_control question_stability.py verify
run_topic_control stable_reader.py embed --physical="$card"
run_topic_control stable_reader.py prepare
run_topic_control stable_reader.py score --physical="$card"
run_topic_control stable_reader.py quote --physical="$card"
run_topic_control stable_reader.py verify
run_topic_control stable_report.py dry
run_topic_control stable_report.py freeze
run_topic_control stable_report.py report
run_topic_control stable_report.py verify
```

`question_stability/changes.csv` 给出每对提问的原比较、换一篇后的变化和两组归属。原文偏好的 73 对中有 43 对同向、8 对并列、22 对反转。预测得失的 22 对中有 14 对同向、8 对并列。两组各 57 对、重合 38 对。本次抽样未覆盖所有可能的对照子集，不能把不同训练种子当成不同抽样。配对不确定性按历史时点报告。

## 需要在每个时点重新提问吗

`fresh_queries.py` 固定当前的预测需求、标题范围、资料库、读一篇的预算及是否尝试检索，单独替换送入排序器的搜索词。包括自动检索、未训练、新旧提问策略、学习稳定偏好及同量随机训练。当前没有合法请求时三组都不执行。历史只在同一任务、提问者和训练种子内向前累积。

- 用本期请求检索。
- 复用上次有效请求，首次有效时三组相同。
- 一直复用首次有效请求。后续只能查本期截止时点可见的资料，不能搬用首日的报道或预测。

原文核验三组都对照本期问题。这个指标天然偏向能回答本期问题的提问，不能直接推断预测精度。预测器看不到搜索词。请求更新是否有助于降低预测损失，仅在允许使用真实反馈的训练任务上核对。固定的问题仍有机会因为新闻库变化，检索到新材料。先完成选文与问题稳定性研究，再复用它们的向量和读文缓存。

```bash
run_topic_control fresh_queries.py dry
run_topic_control fresh_queries.py design
run_topic_control fresh_queries.py prepare
run_topic_control fresh_queries.py score --physical="$card"
run_topic_control fresh_queries.py quote --physical="$card"
run_topic_control fresh_queries.py verify
run_topic_control fresh_report.py dry
run_topic_control fresh_report.py freeze
run_topic_control fresh_report.py report
run_topic_control fresh_report.py verify
```

`fresh_requests/metrics.csv`、`paired.csv` 和 `outcomes.csv` 分别保存各项均值、对应时段配对结果和逐例检索变化。配对分析保留每个时点，按训练种子对齐。原问题的全部汇总必须复现。历史请求对照在训练期内完成，不涉及新增测试集评分。

## 概率改善有没有转化为改判

原文支持不等于预测正确。用 `training_effects.py` 对已保存的训练期概率做补充诊断。只允许此前通过预检的任务使用训练期真实结果。选择器的部分回报在设计该诊断前已经看到，本项仅用于解读行为，不用于选择流程。预设概率最大类，不改分类阈值，三种子逐位置投票。读取结果前核对提问、选文和沿用旧请求三项实验的全部预测文件，相同对照的概率必须逐项相等。缺失、失败和原样保留概率的请求均进入分母。

```bash
run_topic_control training_effects.py dry
run_topic_control training_effects.py register
run_topic_control training_effects.py freeze
run_topic_control training_effects.py report
run_topic_control training_effects.py verify
```

`fresh_requests/prediction_diagnostics/` 保存全部 27 组指标、三种子、77 项配对时间块区间和多数票变化。主块长 8，另列 4 与 16。每项使用相同日历上的 20,000 次配对重抽样，宏 F1 另附同组校正区间。训练任务样本很少，不能将其结果替代全任务比较，也不用于调参。

## 标题排序变化怎样传到预测

`position_read.py` 在题目与材料都固定时，读取循环换位后选中的报道。保留原顺序、换位后及两次选择一致才采纳的三个条件。两次结果不一致时，第三个条件退回检索第一条。两次均放弃时仍放弃。没有合法请求时都不读。该对照需要多判断一次标题，正文仍最多一篇。它只对这两种排列对称，不能推断对任意排序都稳定。

先完成标题排序检查、提问稳定性和当期与历史请求的读取。可在历史请求刚登记完阅读清单时先做 `design`，等待所有原有阅读结束再执行 `prepare`。已有请求根据完整阅读提示去重，区分标题、发布时间或其他元数据不同但正文相同的材料。

```bash
run_topic_control position_read.py design
run_topic_control position_read.py prepare
run_topic_control position_read.py score --physical="$card"
run_topic_control position_read.py quote --physical="$card"
run_topic_control position_read.py verify
run_topic_control position_report.py dry
run_topic_control position_report.py freeze
run_topic_control position_report.py report
run_topic_control position_report.py verify
```

`search_result_choice/position/reading/` 记录所有分配与原顺序的交叉核对。四种提问方式各保留直接读首条，以及两种选文模型各自的三种展示条件。配对表中原文核验的精确检验针对各时点是否通过，多数票合并三个训练种子。预测概率变化、类别变化与改进次数另列。重复使用同一训练时段，区间仅作诊断。

## 按真实可见时间更新提问模型

原先任务内按时间切分，但各任务起始年份不同。若共用一份在全体第一段上完成训练的提问权重，2012 年的请求也可能吸收 2019 年的其他任务经验。原资格检查位置也晚于前两段训练。`dated_plan.py` 从早期训练段检查各任务先验，整轮清除用真实预测得失更新提问的样本。只保留第一段的原文支持比较，要求每个源时点预测窗口严格早于本次发问截止时刻结束。所有任务共享同一套更新规则。

按每个发问时点重新计算当时可用的训练对。每一份不同的训练历史，从原模型分别训练全部可用对、两种阅读下偏好一致的对、按任务等量随机对照。相同历史共享权重。每次只用可见的训练对决定抽样，未发生的对不进入随机程序。复用原有首条阅读、未训练提问和自动检索。候选新闻按刊发时刻和适用时段重新检查。此处控制的是实验产生的训练反馈，不代表能移除预训练知识、历史资料补录或研究者已经看过真实结果的影响。

```bash
run_topic_control dated_plan.py test
run_topic_control dated_plan.py prior
run_topic_control dated_plan.py design
run_topic_control dated_plan.py verify
run_topic_control dated_fit.py preflight
run_topic_control dated_fit.py train --physical="$card"
run_topic_control dated_fit.py check
for mode in all durable random; do
  run_topic_control dated_fit.py "$mode" --physical="$card"
done
run_topic_control dated_fit.py verify
run_topic_control dated_reader.py embed --physical="$card"
# 先完成换位阅读，复用全部相同提示
run_topic_control dated_reader.py prepare
run_topic_control dated_reader.py score --physical="$card"
run_topic_control dated_reader.py quote --physical="$card"
run_topic_control dated_reader.py verify
run_topic_control dated_report.py dry
run_topic_control dated_report.py freeze
run_topic_control dated_report.py report
run_topic_control dated_report.py verify
```

`dated_questions/preflight.csv` 记录基础预测、平衡准确率与保持边缘分布的置换结果。缺少先验的任务单独标注。`availability.csv` 记录每次提问可用的训练对数、最后一条反馈时间和排除数。`metrics.csv` 和 `paired.csv` 保留训练诊断及配对区间。第一段 107 个时点，第二段 107 个时点。第二段只有原来获准的训练任务保留预测损失诊断，不用于拟合或选优。核验率衡量回答和引文，不能当作预测准确率。

## 同一个预测问题下，哪篇资料有用

原核验将每个搜索者自己的请求交给阅读器。即使两次打开完全相同的原文，也可能因提问目标不同得出不同判断。在提问稳定性检查的 260 组跨策略同文同片段记录中，44 组出现过分歧。为隔离查询文本的影响，第二种核验只给历史、常规背景、统一的预测任务和该次阅读的材料。不同策略得到同一文章同一片段时，核验输入必须逐项相同。

第一训练段重用 73 对原文偏好及两边的原始选文。仅当原先较差的提问在统一问题下得到更高的直接回答概率乘引句核对结果时交换训练方向。相等时保留原顺序。这是在原有训练对上纠正偏好，没有将全部数据重新配对。对照组在每个真实可见历史内按任务交换相同数量的随机训练对。保留不交换组、自动检索与未训练提问。无新实验使用测试答案或旧评估结果挑选训练方向。第二训练段每个新问题最多读一篇。两种核验只用于分析，不改变预测概率。

```bash
run_topic_control shared_judge.py test
run_topic_control shared_judge.py design
run_topic_control shared_fit.py test
run_topic_control shared_report.py test
run_topic_control shared_report.py register
run_topic_control shared_judge.py score --physical="$card"
run_topic_control shared_judge.py quote --physical="$card"
run_topic_control shared_judge.py credit
run_topic_control shared_judge.py verify
run_topic_control shared_fit.py preflight
run_topic_control shared_fit.py fit --physical="$card"
run_topic_control shared_fit.py check
run_topic_control syntax_fallback.py test
run_topic_control syntax_fallback.py register
# 登记下文的历史提案对照并收集早期反馈
run_topic_control initiative.py test
run_topic_control initiative.py plan
run_topic_control initiative_policy.py test
run_topic_control initiative_policy.py register
run_topic_control initiative_report.py test
run_topic_control initiative_report.py register
run_topic_control initiative.py score --physical="$card"
run_topic_control initiative.py quote --physical="$card"
run_topic_control initiative.py feedback
run_topic_control initiative.py verify
for mode in target sham; do
  run_topic_control shared_fit.py "$mode" --physical="$card"
done
run_topic_control shared_fit.py verify
run_topic_control generation_quality.py audit
run_topic_control generation_quality.py verify
run_topic_control shared_reader.py embed --physical="$card"
# 在打开本轮文章前保存自主查询与自动检索的分配
run_topic_control initiative_policy.py assign
run_topic_control initiative_policy.py verify
run_topic_control shared_reader.py prepare
run_topic_control shared_reader.py score --physical="$card"
run_topic_control shared_reader.py quote --physical="$card"
run_topic_control shared_reader.py verify
run_topic_control shared_report.py freeze
run_topic_control shared_report.py report
run_topic_control shared_report.py verify
```

`shared_question/directions.csv` 保存交换方向，`metrics.csv` 和 `paired.csv` 分开汇总统一目标的通过率与各自原查询的通过率。`forecast_*.csv` 只对既有训练许可范围记录概率和类别变化。统一核验仍使用参与反馈的同一冻结 9B，核验得分增加不构成独立的准确性证据。所有比较都是训练期机制检查。

## 只有格式失败时才委托自动检索

原文偏好的三种训练方式一共分配 963 次请求，其中 59 次格式失败。另两组有 53 次格式失败。用 `generation_quality.py` 诊断五种方式的 1,605 次输出，保留真实解析状态。全部 112 次格式失败集中在三个天气任务，101 次有重复的连续四词段。47 次在第二个分隔符后只重复了先前字段或其前缀，只有 23 次初始两个字段符合原提示长度。该标记只描述语法，不代表语义正确。按原文偏好全量训练、统一问题交换、随机交换的格式失败数依次为 16、40、13，失败比例不能从结果中扣除。

事先登记一项只使用训练归档的检查。在读取统一核验结果之前，规定仅当提问无法解析且尚未发起搜索时，沿用当前时点、当前种子的自动检索。主动放弃、查无结果、没有找到引文、核验未通过均不可换一篇。规则只依赖检索前已经知道的信息，每次仍最多读一篇。

```bash
# 上一节已在 shared_fit.py verify 前登记
# 完成 shared_report.py verify 之后
run_topic_control syntax_fallback.py report
run_topic_control syntax_fallback.py verify
```

`shared_question/fallback` 中记录原分配和回退后实际读取的来源、同文同段比例，以及智能体与自动检索各自独有的可核验回答。源名称指资料库的来源字段，可能是资料类型，不能当成独立发布机构计数。预测损失直接复用已冻结的训练回报。另行对照双方都要求通过统一问题核验的情形，此时未通过的预测保持背景概率，损失减少量为零。没有新增模型调用或读取标签。这个对照不计算新的分类 F1。

## 在检索前判断是否采用自主提案

智能体也会学到一些很好回答、却不能补充预测的问题。这里把原训练段的所有提案与自动检索放在同一标准下对照。每个时点有三个自主提案和一条自动请求，统一问原文能否提供与该预测有关的新事实。第一段共 107 个时点，428 条请求，349 组不同阅读输入。复用已有 146 份统一判断，仅新增 203 份。三个提案共享同一时点，不能视作三个独立样本。

1. 每个提案与同一时点的自动请求配对。仅自主通过记为 +1，仅自动通过记为 −1，其余为 0。保留所有记录和发布时钟，不看真实类别。
2. 当前请求只能使用在其截止时刻前已经结束预测窗口的第一段经验。用相同的 Qwen3-Embedding-0.6B 向量，分别计算当前与历史自动请求、当前与历史自主提案的余弦相似度，取两项平均的最近一条。所有任务共同使用一个历史池。只有最近经验为 +1，才采用自主查询。主动停止仍然停止，格式错误用自动检索。
3. 对照在每个可见历史内按任务打乱整组三条反馈，保留题目与原文关联、任务分布和同一时点内反馈的相关性。再比较始终自动、始终采用有效的自主查询、真实历史与打乱历史。部署时只发一次请求，不看两边搜出来的文章再选。打乱不保证最终使用自主请求的数量相同。
4. 先保存决策和散列，再生成第二段的共同核验输入。复用同一时点、同一种子的已有阅读、概率变化和核验结果。历史阶段要付出探索和核验的额外成本。期间不载入预测答案，历史经验可用于检索诊断，不能推断对后续真实预测的独立增益。

前面的统一核验命令中已包含历史提案的登记、读取和决策冻结。完成格式回退分析后，只需执行以下汇总步骤。

```bash
# 在 syntax_fallback.py verify 完成之后
run_topic_control initiative_report.py report
run_topic_control initiative_report.py verify
```

`shared_question/initiative/feedback.csv` 保存第一段的配对经验，`decisions.csv` 保存每个选择的历史截止时间、最近提案和所用反馈。用 `metrics.csv`、`paired.csv` 和 `outcomes.csv` 查看原文支持率、独有贡献与遗漏、已获准的历史预测损失及所有处理路径。

## 检查查询选择是否过度依赖个别历史经验

`initiative_audit.py` 使用已冻结的决策、检索记录和本地向量库。先核对每个请求、候选历史及相似度，再移除最相似历史时点的全部三条提案，其余经验和对照组已经打乱的反馈均维持不动。记录下一条经验是否也支持自主提问，不按新选择检索、修改预测或评分。

```bash
# 在 shared_reader.py prepare 和 initiative_policy.py verify 后
run_topic_control initiative_audit.py test
run_topic_control initiative_audit.py inspect
# 在 initiative_report.py verify 后
run_topic_control initiative_audit.py observed
run_topic_control initiative_audit.py verify
```

`shared_question/initiative/concentration/totals.csv` 区分分配次数、预测时点、历史时点和去重文章。重复阅读指同一任务、提问方式、训练种子和决策规则此前已经读过该文章，包括此前由自动查询读到的文章。`observed.csv` 只按重复与否、是否有第二条正向经验分解原始决策的核验得失。检查是在观察选择分布后增加的，不能用于方法筛选。

## 把与自动检索的差值直接用于提问训练

在冻结第一训练段 `initiative/feedback.json` 之后，`delegate_train.py` 对每个时点的三条新闻提案分别比较同一条自动请求。统一核验只有自主成功，就把实际生成的完整主题和搜索词作为较好输出，`DEFAULT` 作为较差输出。只有自动成功则方向相反。平局保留记录，不产生梯度。模型在下一时点可以生成新的自由查询、明确交给标准查询、或停止。前两项各查一次，停止不查，格式错误单列并沿用自动。训练用原有 9B 低秩更新、三个随机种子和严格的全球时间截断，不读取预测答案。

随机对照按任务和同一时点的非平局条数分层，打乱整个时点的偏好符号。两边看见的提案、正负数量和优化步数相同。另用同一提示的未训练 9B 分开衡量提示的影响。两个可见历史分别有 87 和 125 次非平局比较，不能把这些次数理解为独立样本数。

```bash
# 延续本页 run_topic_control 和 3090 的 card 设置
run_topic_control delegate_train.py test
run_topic_control delegate_train.py register
run_topic_control delegate_train.py fit --physical="$card"
run_topic_control delegate_train.py check
for method in paired shuffled initial; do
    run_topic_control delegate_train.py "$method" --physical="$card"
done
run_topic_control delegate_train.py verify
```

训练提案和自动查询都受到同一发布时间过滤、检索器和单条阅读限制。沿用同一 9B 检查是否直接回答统一的预测问题并附有连续原文。所有查询动作先保存，再复用同一时点、同一材料和同一片段的判读。分析保留所有失败与放弃，不根据新增回答数换方案。该环节只检查新闻证据，没有新增预测评分。

```bash
# 在原始统一核验和格式回退分析完成后，复用现有阅读缓存
run_topic_control delegate_read.py test
run_topic_control delegate_report.py test
run_topic_control delegate_report.py register
run_topic_control delegate_read.py embed --physical="$card"
run_topic_control delegate_read.py freeze
run_topic_control delegate_read.py prepare
run_topic_control delegate_read.py score --physical="$card"
run_topic_control delegate_read.py quote --physical="$card"
run_topic_control delegate_read.py verify
run_topic_control delegate_report.py report
run_topic_control delegate_report.py verify
```

`shared_question/delegation/` 下的 `schedule.csv` 记录每段可用反馈，`metrics.csv` 和 `paired.csv` 给出逐任务、等权和合并统计，`outcomes.csv` 区分实际动作、重复阅读和相对自动检索的核验得失。

## 检查同一条引文是否已读

`quotation_history.py` 是在观察到重复引用后添加的审计。每个任务、提问方式、决策规则和种子各自按时间积累已经看到的正文片段，从当前训练段开始时清空。对原本通过核验的引文，在更早的所有实际阅读片段里检查连续匹配，统一空白，保留大小写。早先无需通过核验。自动和自主路径遵循同一判断。记录此前是否已经摘录过同一句，单独统计。它不能排除同一事实被改写，也不能证明旧事实已失效。

`training_exposure.py` 检查第一段的训练信号是否也受重复引文影响。按当时实际探索路径，每个时点读取三条自主建议和一条自动建议，全部核对完成后才记为历史。记录同一方法、同一任务下全部已读材料两种范围。只核对原始训练反馈，所有对照和预测均保持原样。

```bash
run_topic_control quotation_history.py test
run_topic_control quotation_history.py report
run_topic_control quotation_history.py verify
run_topic_control training_exposure.py audit
run_topic_control training_exposure.py verify
```

第二段全量明细和配对区间在 `shared_question/quotation_history/`，第一段反馈对照在其下的 `training/`。这些附加检查只解释已观察的机制，不能替代前瞻实验。

## 用此前读过的正文修正训练奖励

仅在最早训练段，根据当时已读的正文修正自主与自动之间的查证差值。同一时点四条探索路径的先后不影响奖励。另在原来同一任务、提案位置、两边是否答对、后续可见时间范围完全相同的样本中，按固定种子随机移动同样数量的奖励变化。两组的训练次数和正负偏好数量相同，允许重合。从原始模型训练，只补算尚未缓存的训练输入，原模型和预测归档保持不变。

```bash
run_topic_control credit_correction.py test
run_topic_control credit_correction.py register
run_topic_control credit_correction.py fit --physical="$card"
run_topic_control credit_correction.py check
for method in unused matched; do
    run_topic_control credit_correction.py "$method" --physical="$card"
done
run_topic_control credit_correction.py verify
run_topic_control credit_read.py test
```

检索时不强行排除读过的文章。这样可以单独测量训练奖励改变后，提案内容和是否沿用自动查询的决定有没有改善。主统计要求摘录在本方法之前实际读过的片段中没有出现，另报原始核验率。对历史记忆策略只更新原最近邻的反馈符号，所有查询和邻居身份不变。

```bash
run_topic_control credit_report.py test
run_topic_control credit_report.py register
run_topic_control credit_read.py embed --physical="$card"
run_topic_control credit_read.py lock
run_topic_control credit_read.py prepare
run_topic_control credit_read.py score --physical="$card"
run_topic_control credit_read.py quote --physical="$card"
run_topic_control credit_read.py verify
run_topic_control credit_report.py report
run_topic_control credit_report.py verify
```

结果在 `shared_question/quotation_history/repeated_credit/`。查看 `history.csv` 的时间分组和对照重合数量、`amendments.csv` 的全部原始和新版反馈、`metrics.csv` 和 `paired.csv` 的真实与随机改动差异、`outcomes.csv` 的阅读和引文记录。只比较已用于训练研究的原有时点，未读取预测结果标签，不能把这些分析当成独立检验。

## 无需模型即可核对结果文件

在持有本轮归档的机器上从项目根目录执行。脚本只依赖 Python 标准库，按原始清单检查预测及汇总文件的哈希、样本配对、日期和种子，核对表内已有七项任务指标的均值。不读取原论文测试答案，不重新预测或评分。仅有仓库源码时不具备本地研究归档。

```bash
python3 "$ex/verify_package.py" --through delegation
python3 "$ex/verify_exposure.py"
```

可选 `--through timing`、`--through ordering`、`--through calendar`、`--through shared`、`--through fallback`、`--through initiative`、`--through omission`，分别检查到重新提问、标题换位、按真实日期训练、统一核验、格式回退、历史决策和历史依赖。`--through delegation` 还会核对自动查询与自主提案的实际训练反馈、时间可见性、交给自动检索时的内容一致性以及汇总比例。其他服务器可用 `--root` 指向本轮归档根目录。清单可发现本地文件缺损和意外改动。

`verify_exposure.py` 会先完成基础核对，再验证引文记录、第一段奖励改动、时间切分、两组训练样本的可比性，以及最后一轮缓存分类的一致性。可以使用 `--initial-only` 只检查到修正奖励前的引文记录。

离线脚本还会逐一匹配两轮直接训练的 24 份权重、原始提案、实际请求与可用时间。表中的格式错误按原执行解析器计算。能执行的请求仍可能违背提示，例如原直接训练 21 次自主搜索里有 13 次包含四位年份，2 次超出词数要求。重复奖励修正后 5 次自主搜索中仍有 3 次包含年份，1 次有重复的连续四词片段。两轮共 1,391 份原始生成记录，实际命中材料均在该次截止时可用。计数不改变已经冻结的请求和结果。
