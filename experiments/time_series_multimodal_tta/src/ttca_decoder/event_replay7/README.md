# 根据过去的预测得失选择要查的新闻

这轮复用原七项训练数据。问题是，在读一篇的预算下，智能体能否在检索前就选出一个有助于预测的问题。没有重新选择常规信号源。原论文的测试答案与训练集最后五分之一均不在本轮读取范围。

## 时间与数据

| 阶段 | 样本数 | 用途 |
|---|---:|---|
| 原训练集前段中的支持集 | 1,906 | 已有常规预测器的历史支持 |
| 较早学习段 | 631 | 预检、提出问题、检索以及提问偏好训练 |
| 校准段 | 643 | 在已取得的预测结果上选定证据强度 |
| 历史比较段 | 1,067 | 冻结所有预测后统一回看，已经在旧研究中使用过 |

切分沿用原训练期的 60/20/20，前 60% 内再按时间划分 60/20/20。表中没有列入边界间隔。所有学习和校准数据必须在目标时段开始之前已经结束。不同任务可以共享早先的经验，不能借用日期更晚的反馈。二十个天气样本的实际资料截止日比目标日早一天，保留这两个时间，不向后移动截止时点。

本轮根据固定常规背景模型在较早学习段的预测确定适用范围。采用保持类别边缘分布的 10,000 次置换，要求正 κ、单侧 p 小于 0.05、类别齐全且超过 30 例。小样本只做诊断。纽约、旧金山、休斯敦、日经满足要求。其余三项照常输出预测和统计，不用于提问奖励和权重选择。此前研究的预检名单另行统计。

## 智能体学习的对象

1. 冻结的 9B 读取序列摘要、常规输入名称、预测先验和时窗，自由写一条新闻查询。第二次只看到第一个提问，不知道它查到了什么，可以另提一个方向。允许放弃。没有固定的主题或来源列表。
2. 学习段实际执行这两条查询。两条都命中且正文片段不同，才有可能产生训练偏好。预测器读一段原文，输出对所有候选类别的证据质量以及“证据不足”的概率。它看不到问题作者、搜索词或检索排名。
3. 设原预测为 p，把类别证据质量记作 q，剩余概率为证据不足。更新方向 d 等于 q 减 p 乘 q 的分量和。有界更新为 p 加 αd。当全文没有可用证据时，更新精确为零。对真实类别指示向量 y，奖励 2(y−p)·d 衡量加入少量该证据时平方概率损失下降的速度。各训练种子先算奖励再平均。相同片段及相同得分均无偏好。
4. 只更新写查询的 9B 最后一层下投影的秩 8 低秩参数。每个历史前缀使用三个训练种子 2022、2024、2026，学习率 0.0002，批大小 2，更新三遍。另训练一组在同任务内打乱偏好方向的对照，保持正负数量。没有更新常规分类器、向量模型或证据阅读器。
5. 在此后的时点，冻结的 9B 仍提出两个自由问题。训练后的参数对两条完整查询的逐词平均对数概率变化进行比较，在打开任何正文之前选一个。第一条主动停止时尊重停止。第一条解析失败才尝试可用的第二条。选题更新改变最终发出的查询。主实验不把参数更新解释成从头生成两次新文本。
6. 登记选择后再取得所有消融路径所需的结果，重复的提示只执行一次。主策略最多读取一篇的一段。两个问题都执行的成本属于训练和离线对照，提问及比较所需的额外计算另计。

## 相同预算下比较

归档含 16,986 篇有正文的新闻、地方预报讨论、其他通报及公开声明，其中相同全文在同一时点只保留一次。搜索覆盖 120,648 个有重叠的片段。同一机构的地区性材料按公告元数据限制适用范围。当地短时通报最多回看 12 小时，其他消息 14 天。保留先于截止时间的版本，不能视为覆盖全网。向量来自本地 Qwen3-Embedding-0.6B，查询与正文另计算当期词项匹配。原文存放在本地缓存中。每次读至多 1,500 个正文字符及标题，标题组只保留可用时间、发布者和标题。

两种自动检索分别使用目标问题加历史摘要、仅目标问题。还有固定背景、未训练首问、第二问、打乱偏好、保留标题、同样读取次数、自动补位以及分别校准各自证据强度等对照。所有策略共用同一时点进入预测前的 64 步决策历史，防止前一天不同的决策被误算成今天新闻的作用。统一强度在较早完整的校准段按主组和两种自动组的平均宏 F1 选择，同分看 AUROC，再同分用更小强度。只在比较以前设定过的候选值中选择。未经选择的 1/4 强度另列。

主表对七个任务等权。给出各任务宏 F1、κ、平衡准确率、AUROC 和三个训练种子的均值及样本标准差。按共享日期做配对循环时间块抽样，20,000 次，主块长 8，另报告 4 与 16。六个主比较报告原始及多重校正的区间。精确 McNemar 检验按同一时点的三个种子多数票计算。单条确定性生成只运行一次。这里的区间描述重复开发中的不确定性，不能证明在独立时段通过了验证。

## 补充检验，直接改写查询

学习段的 631 次首问全部可解析，去掉日期和大小写等差异后，从 454 种写法降到 239 种。出现这种集中现象后，在取得训练奖励之前另行登记了直接生成组。将同一批更新过的模型参数用于逐词生成，允许直接写出两个候选之外的新搜索词。该组不先读候选或历史比较期的正文，不依赖另一组查询，按三个训练种子分别执行。它与学习选题的主组共用已登记的检索器、时间边界、阅读器和证据权重。相同阅读提示复用缓存。额外给出只留标题和固定强度的结果。新增比较单独标明，保留原六个主比较和校正口径。

## 运行环境

沿用相邻 event_evolve7 的依赖和历史归档。需保留原训练窗口、event_policy7 的摘要、event_delta7 已有背景与 TimeCAP 9B 参考预测、event_free7 的完整文本归档及其签名、两个模型的本地文件。研究分支只提交代码、依赖和说明，不提交正文、预测、标签、模型或本地缓存。单卡使用共享启动器，物理 0 对应逻辑 2，物理 1 对应逻辑 3。它只接受这两张 RTX 3090。加载权重前核验型号、空闲显存、进程和可见设备。

以下命令从项目根目录执行。遇到中断先查看运行目录对应的完成标记。有完成标记时保留已有结果。没有标记的模型调用复用相同提示的缓存。提问、文章向量和低秩参数分别存储，可以分阶段执行。

```bash
set -euo pipefail
runner=experiments/time_series_multimodal_tta/src/ttca_decoder/event_replay7/run.sh
card=0
bash "$runner" replay_data.py
bash "$runner" replay_archive.py
bash "$runner" replay_plan.py
bash "$runner" test_replay.py
bash "$runner" test_predictions.py
bash "$runner" replay_lora.py test
bash "$runner" replay_score.py test
bash "$runner" replay_score.py register
bash "$runner" replay_audit.py archive
bash "$runner" write_direct.py register
bash "$runner" joint_replay.py test
bash "$runner" joint_replay.py register
bash "$runner" replay_index.py --physical="$card"
for phase in fit calibrate replay
do
    bash "$runner" replay_propose.py "$phase" --physical="$card"
    bash "$runner" replay_retrieve.py embed "$phase" --physical="$card"
    if [[ "$phase" != fit ]]
    then
        bash "$runner" replay_lora.py "$phase" --physical="$card"
        bash "$runner" replay_language.py "$phase" chosen
    else
        bash "$runner" replay_language.py fit both
    fi
    bash "$runner" replay_retrieve.py search "$phase"
    bash "$runner" replay_read.py "$phase" --physical="$card"
    bash "$runner" replay_audit.py "$phase"
    case "$phase" in
        fit) bash "$runner" replay_feedback.py
             bash "$runner" replay_lora.py fit --physical="$card" ;;
        calibrate) bash "$runner" replay_predict.py calibrate ;;
        replay) bash "$runner" write_direct.py generate --physical="$card" ;;
    esac
done
bash "$runner" read_direct.py embed --physical="$card"
bash "$runner" read_direct.py search
bash "$runner" read_direct.py read --physical="$card"
bash "$runner" read_direct.py freeze
bash "$runner" replay_predict.py freeze
bash "$runner" joint_replay.py score
bash "$runner" joint_replay.py check
bash "$runner" replay_table.py
```

归档存于 runs_timecap_ttca 下的 timecap_event_replay7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26。baseline/preflight.csv 提供基础预测器预检，learn/feedback.csv 为真实训练信号，choices 下的文件在查阅原文前落盘，calibration/grid.csv 为仅包含校准期的选择记录，forecasts/audit.csv 提供回退和改判数。evaluation 下的 metrics.csv、seeds.csv、paired.csv、changes.csv、use.csv 和 trace.csv 分别记录方法均值、逐种子结果、配对时间块区间、证据及判决差异、阅读次数与配对变化。


若索引、学习段两份提问及实验登记已经完成，可用同一目录的 `bash finish_replay.sh` 一次执行后续步骤。它先等本次学习和校准提问释放文件锁，核实已有产物，剩余工作分配给物理 0、1 两张 3090，最后统一冻结和统计。请勿同时手动执行相同步骤。每次启动使用不同的日志文件，忙卡或中断时保留缓存，遇到依赖缺失或校验失败停止。只有日志中的 finish 完成标记、两组冻结记录、evaluation/complete.json 和 ablation.md 同时存在，才表示整轮结束。

### 中断恢复与用卡检查

在项目目录执行 `python3 experiments/time_series_multimodal_tta/src/ttca_decoder/event_replay7/test_handoff.py` 可用模拟驱动检查恢复逻辑。已完成的查询向量在 CPU 上核验请求、版本和文件摘要。已经登记的选题和阅读结果跳过 GPU 步骤。物理 0 和 1 分别对应逻辑 2 和 3。发现其他计算进程、错误卡型或错误读数时停止。只有在没有计算进程但显存或利用率尚未恢复时才短暂复查，最多 12 次，仍要求至少 22,000 MiB 空闲显存且利用率不超过 5%。每次检查写入本次分支日志。模型加载前还会核对设备型号和标识。

### 从提问到最终判决

完成联合评分后，在本目录执行 `bash run.sh query_effects.py`。程序只读取已登记的提问、冻结预测、证据阅读记录及已有分数，不读取预测目标答案。它核对选题和生成两条路径的样本、训练种子、阅读提示、正文遮蔽对照及原评分中的改判计数。计算结果单独保存在 `diagnosis` 下。

* `routes.csv` 记录每个任务中，有多少次更换问法、跳出两条候选、获得新文章或新片段，以及证据不足为最可能选项的次数。去日期只用于描述文本差异，实际搜索不删除日期。日历模式、数字及词数范围单列，和无法解析的次数分开。日历模式可命中普通单词，数字也可能来自实体名。“不同于两个候选”限同一次预测，不能视作发现独立的新事实。
* `changes.csv` 记录同一对方法间文章、片段、阅读提示、后验概率和分类的差异。分配总数为 1,067 个时点乘 3 个训练种子。多数票、改对及改错按 1,067 个时点计数。文章变化和正文变化分别统计，标题组读取同一篇的标题，正文对照依靠阅读提示区分。概率变化不等于分类变化，证据不足概率最高也不等于精确回退。
* `preferences.csv` 按任务统计训练时两条查询相对不更新的边际奖励符号。两条均为负时，排序训练仍会偏好其中损失较小的查询。该符号只衡量训练期的概率损失方向，不能当作后来分类的对错。
* 对双方都实际阅读且提示不同的分配，`changes.csv` 另分成双方证据均不足、从不足到有方向、从有方向到不足、方向相同和方向不同。方向取阅读器概率最大的选项，仅供解释，不参与计算更新。
* `sources.csv` 将预测记录的文章及片段校验值与截止前存档逐一匹配。每个任务及共享日历分别报告不同文章和不同片段数、材料发布到查询截止时间的小时数分布。每次分配等权，三次训练可能选中同一篇，独立文章数会去重。
* `verified.json` 绑定原评分、训练反馈及四份诊断文件的摘要。`bash run.sh test_query_effects.py` 使用人工构造的数据检查计数与配对。

最后执行 `bash run.sh query_report.py` 生成 `diagnosis/summary.md`。该表验证七项等权和三个种子的汇总结果，区分同模型学习选题与直接写查询，列出共同强度、逐任务分数、配对区间、改判、实际回退和缺失。该步骤不训练、不做推理、不读取答案。

### 候选库与阅读片段的字面覆盖

从项目根目录执行以下只读分析命令，生成 `diagnosis/mentions.csv`。这是读完主实验材料后追加的描述性检查。词表不参与发问、筛选、检索或预测。每项任务比较可见库中有任意一篇全文提到目标词的时点数、命中文章含词的次数、阅读器实际收到的标题或正文片段含词的次数。检查不区分相关与无关提及，也会漏掉同义指代和未写出地名的地区通报。不能把它当作事实核验率。

```bash
EY=experiments/time_series_multimodal_tta/src/ttca_decoder/event_replay7
bash "$EY/run.sh" mention_audit.py \
  --term weather_ny '\bnew york\b|\bnyc\b' \
  --term weather_sf '\bsan francisco\b' \
  --term weather_hs '\bhouston\b' \
  --term finance_sp500 '\bs\s*(?:&|and)\s*p\s*[- ]?500\b|\bspx\b' \
  --term finance_nikkei '\bnikkei\b' \
  --term healthcare_mortality '\bpneumonia\b|\binfluenza\b|\bflu\b' \
  --term healthcare_positive '\binfluenza\b|\bflu\b'
```

### 偏好奖励与改判方向复查

在本目录运行 `bash run.sh feedback_review.py`。需要已完成联合评分和 `query_effects.py` 核验。程序在 `diagnosis/cost.csv` 中统计两条查询都损害背景概率的训练对数，在 `diagnosis/directions.csv` 中对照已有多数票和改对、改错标志。两项均只做诊断，不选择新的查询、参数或阈值。

对每一个训练时点，设更新为 $p+\alpha d$，已保存的奖励为 $R=2\mathbb E[(y-p)^\top d]$，期望取不同训练种子的均值。按各类别平方误差之和的一半定义布里尔损失，平均损失变化恰为 $(-\alpha R+\alpha^2\mathbb E\lVert d\rVert^2)/2$。因此无须重新读标签即可核对平均概率损失。若两个奖励都为负，两条路径都会增加平均概率损失，即使它们之间有明确的偏好次序。这项结论不等同于宏 F1 变化。
