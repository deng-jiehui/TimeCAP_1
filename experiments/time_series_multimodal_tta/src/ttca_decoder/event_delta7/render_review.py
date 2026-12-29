"""Render a Chinese summary from completed aggregate tables only."""
from pathlib import Path
import csv
from delta_config import OUT,HOME,LOCK,TASKS,sha,read,publish,utc
from assess_train import REPORT,COMPLETE,verify_score

PAGE=HOME.parents[4]/"research/decoder/timecap-event-delta7.md"
LABELS=("纽约天气","旧金山天气","休斯敦天气","标普 500","日经 225","流感死亡率","流感阳性率")
DISPLAY={"bert":"TimeCAP 编码器","zero_example":"9B 只读当前摘要","five_examples":"9B 读五个相似案例",
"timecap_half":"TimeCAP 等权融合","timecap_9b":"同 9B 的 TimeCAP 对照","history_only":"仅序列统计",
"history":"序列与摘要","semantic":"固定背景，无事件","base":"同等校准，无事件","previous_main":"前一版搜索",
"automatic":"初版的自动检索对照","agent":"只学概率收益","credit_auto":"分类反馈版的自动检索对照",
"credit":"加入分类收益的自主搜索","credit_masked":"追问时遮住首篇正文","credit_first":"只读首篇",
"credit_brier":"同策略去掉分类收益","credit_rule":"加入自拟规则","replace":"等量替换第二篇",
"surprise":"按历史预期校正的自主搜索","surprise_auto":"按历史预期校正的自动检索",
"budget":"学习追问内容和停止","budget_autostop":"只学习是否继续常规检索","deployment":"事先锁定的最终方案"}
PAIRS=(("deployment","timecap_9b","最终方案与同模型 TimeCAP"),
       ("deployment","base","最终方案与无事件"),
       ("agent","base","初版自主与无事件"),("agent","automatic","初版自主与自动"),
       ("agent","masked","初版自主与遮蔽正文"),("agent","timecap_9b","初版自主与 TimeCAP"),
       ("credit","base","分类反馈与无事件"),("credit","credit_auto","分类反馈与同读法自动"),
       ("credit","credit_auto_best","分类反馈与单独调好的自动"),
       ("credit","credit_equal","分类反馈与等量自动"),
       ("credit","credit_same_first","分类反馈与同首篇自动续查"),
       ("credit","credit_masked","分类反馈与遮蔽正文"),("credit","credit_first","追问与只读首篇"),
       ("credit","credit_brier","加入分类收益"),("credit_rule","credit","加入候选规则"),
       ("replace","same_lead","等量替换与同首篇自动续查"),
       ("surprise","surprise_auto","校正后自主与自动"),
       ("budget","surprise_auto","学习追问和停止与自动"),("budget_autostop","surprise_auto","学习停止与自动"),
       ("budget_autostop","stop_masked","学习停止与遮蔽正文"),
       ("budget_autostop","stop_equal","学习停止与等量自动"),
       ("budget_first","surprise_auto","只读首篇与自动两篇"))


def rows(name):
    with (REPORT/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fmt(x):
    return f"{100*float(x):.2f}"


def delta(x):
    return f"{100*float(x):+.3f}"


def interval(row,key="f1"):
    return f'[{delta(row[key+"_lo"])}, {delta(row[key+"_hi"])}]'


def render(tables,chosen,sign):
    data={(r["task"],r["arm"]):r for r in tables["metrics"]}
    pairs={(r["task"],r["left"],r["right"]):r for r in tables["paired"] if int(r["block"])==8}
    def mean(arm):
        return data["equal7",arm]
    def diff(a,b):
        return pairs["equal7",a,b]
    def reads(arm):
        z=[r for r in tables["cal_actions"] if r["arm"]==arm]
        if not z:
            return "—"
        return f'{sum(float(v["first"])+float(v["second"]) for v in z)/1067:.3f}'
    final=mean("deployment")
    comp=diff("deployment","timecap_9b")
    g=diff("credit","credit_auto")
    h=diff("credit","base")
    strongest=diff("credit","credit_auto_best")
    control=diff("credit","credit_masked")
    ordinary=mean("timecap_9b")
    curves=sorted(set(chosen))
    route="、".join(DISPLAY.get(i,i) for i in curves)
    intro=f"""# 9B 训练期自主事件搜索与 TimeCAP 同样本对照

## 结论

锁定方案采用**{route}**。七任务等权 Macro-F1 为 **{fmt(final['f1'])}% ± {fmt(final['f1_sd'])}**，本地 TimeCAP 为 **{fmt(ordinary['f1'])}% ± {fmt(ordinary['f1_sd'])}**。差值 **{delta(comp['f1'])} 个百分点**，配对时间块 95% 区间 {interval(comp)}。此处的正负号均以表中前一方案减去后一方案计算。

加入分类收益的自主搜索相对无事件为 **{delta(h['f1'])}**，相对使用同一读法的自动检索为 **{delta(g['f1'])}**，相对单独调好的自动检索为 **{delta(strongest['f1'])}**，相对遮蔽首篇正文为 **{delta(control['f1'])}** 个百分点。单看相对无事件的增益，无法判断自主选词和追问是否有额外价值。若差值区间跨零，方向仍不确定。

本次仅复核原训练期的 1,067 个时点。原论文 1,782 个目标只保存预测，答案继续封存。原论文[表 2](https://arxiv.org/pdf/2502.11418#page=6)的七项等权 Macro-F1 约为 66.53%。样本时期、模型和资料条件不同，不能据此认定已超越原论文。

## 问题与过程

同一摘要和序列可能已包含大部分可预测信息。遇到一份新公告，智能体首先需要判断它是否补充了背景里没有的内容，然后才决定下一篇查什么。训练时把相同问题交给多条检索路径，等结果公布后，比较这些路径对同一次预测的影响。对每个时点只记一份总权重，避免搜索路径多的日期在学习时占更大的比重。

1. 七项共 5,339 条原训练记录。按时间顺序划分，训练前段可用 3,194 条，留 7 个间隔，历史比较段 1,067 条，原留出段 1,071 条不评分。前段再分为 1,906 条早期支持、7 个间隔和 1,281 条反馈记录。反馈记录按时间分成 631 条学习、7 个间隔和 643 条内部校准。
2. 保持预测类别数量的置换检验与上一版筛选共同确定可筛选任务。按真实日期只允许使用已经到期的休斯敦天气和流感阳性率结果，后者不能参与更早日期的选择。其余任务保留在七项平均中。多轮方法设计复用了内部校准段，1,067 个时点也曾用于旧研究，属于历史复核。
3. 首次检索前，9B 自拟事件词和反证词。每个时点从这两种查询、最新发布时段、问题加摘要的广泛查询中选一种。第二步可停下、查直接证据、查反证或查最近更新。主实验只访问已归档且截止前 336 小时内发布的资料。自由写第二条查询的早期诊断使用了另一套概率，排除出主比较。
4. 模型始终使用同一冻结的 Qwen3.5-9B。两项常规背景按原来的提名固定，不把常规选源算作创新。训练更新的是检索决策和证据校正参数。9B 从历史得失中选择一个可执行条件并写出解释，规则消融使用条件编号。没有进行 9B 全参数微调。
5. 初版训练用概率误差。第二版加入改变类别对滚动 Macro-F1 的预期影响。等量替换实验固定首篇和读取次数。后续实验扣除同等背景下通常会得到的证据，固定决策窗口中更早的状态，并让智能体学习第二次检索是否值得。所有选择均在本次历史评分前锁定。

## 七项等权结果

F1、平衡准确率和 AUROC 以百分数表示。± 为三个训练种子的样本标准差，9B 确定性解码只做一次。读取量按全部 1,067 个时点计入空结果，衡量读取的文章数，不代表总推理开销。

| 方案 | Macro-F1 ± 标准差 | κ | 平衡准确率 | AUROC | 篇数 / 时点 |
|---|---:|---:|---:|---:|---:|"""
    out=[intro]
    for arm,label in DISPLAY.items():
        x=mean(arm)
        out.append(f"| {label} | {fmt(x['f1'])} ± {fmt(x['f1_sd'])} | {float(x['kappa']):.3f} | {fmt(x['ba'])} | {fmt(x['auroc'])} | {reads(arm)} |")
    out+=["","仅序列统计一行使用统计预测器。9B 只读摘要一行也没有直接读取原始序列。两行都不能当成 9B 直接读取原始序列的得分。",
          "","## 分任务 Macro-F1","","| 任务 | 数量 | 本地 TimeCAP | 无事件 | 同读法自动 | 分类反馈自主 | 遮蔽正文 | 锁定方案 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t,label in zip(TASKS,LABELS,strict=True):
        keys=("timecap_9b","base","credit_auto","credit","credit_masked","deployment")
        out.append(f'| {label} | {data[t,"base"]["n"]} | '+" | ".join(fmt(data[t,k]["f1"]) for k in keys)+" |")
    out+=["","## 同样本消融","","差值单位为百分点。以 8 个时间步为主，按共同日历联合重采样 20,000 次。修正与误改按三个训练种子的多数票统计。McNemar 精确检验比较的是判对率，不能代替 F1 差值区间。",
          "","| 比较 | ΔF1 | 配对 95% 区间 | 多重比较校正区间 | 修正 / 误改 | 精确 p |",
          "|---|---:|---|---|---:|---:|"]
    for a,b,title in PAIRS:
        v=diff(a,b)
        out.append(f"| {title} | {delta(v['f1'])} | {interval(v)} | {interval(v,'f1_adj')} | {v['fixes']} / {v['harms']} | {float(v['mcnemar_p']):.4g} |")
    out.extend(["","初版相对无事件、自动检索、遮蔽正文与本地 TimeCAP 四项为最初约定的主比较，主时间块的七项平均按四项校正。其他结果按全部配对数校正，仍属探索性分析。另存有 4、16 步时间块敏感性结果。"])
    out+=["","## 检索行为与边界","","遮蔽组仅在决定追问时隐藏首篇正文。仍保留问题、摘要、基础概率、目录、首次查询、发布机构、发布时间及距截止时长。最终读证据时保留真实首篇，因而比较的是正文对检索动作的影响。自由查询不参与主比较，四选一动作采用受限词元打分。"]
    for stage,title in (("cal","训练期比较"),("paper","封存目标")):
        cov=tables[stage+"_coverage"]
        acts=[r for r in tables[stage+"_actions"] if r["arm"]=="credit"]
        loc=[r for r in tables[stage+"_changes"] if r["left"]=="credit" and r["right"]=="credit_masked"]
        n=sum(int(r["n"]) for r in cov)
        empty=sum(int(r["no_result"]) for r in cov)
        same=sum(int(r["common_cutoffs"]) for r in cov)
        fallback=sum(float(r["unread"]) for r in acts)
        diff_docs=sum(float(r["documents_different"]) for r in loc)
        flips=sum(int(r["vote_changes"]) for r in loc)
        fail=sum(int(r["format_error"]) for r in acts)
        missing=sum(int(r["missing_prediction"]) for r in acts)
        spill=sum(float(r["changed_without_current_read"]) for r in acts)
        out+=["",f"{title}共 {n:,} 个时点，其中 {empty} 个没有候选，{same} 处相邻目标日共用资料截止时刻。分类反馈版平均 {fallback:.1f} 个时点没有读取资料，沿用无事件概率。因之前的滚动决策，仍有 {spill:.1f} 个未读时点的类别改变。受限检索动作格式失败 {fail} 次，缺失预测 {missing} 条。遮蔽正文后平均 {diff_docs:.1f} 次返回材料不同，多数票改变 {flips} 条。"]
    out+=["","同模型 TimeCAP 使用原编码器、五个历史近邻和相同摘要，保留等权版本，并在满足筛选条件的任务上用训练期内部样本确定语言投票权重。两套完整系统的外部资料与架构不同。只能用同一背景下的消融归因于搜索。",
          "",f"训练期汇总表、三个种子结果、全部配对、读取记录和无标签变动界限见 [结果目录]({REPORT})。可按[复现说明]({HOME/'README.md'})核对。", "",
          f"评分凭据 \`{sign}\`。原论文目标无评分。"]
    return "\n".join(out)+"\n"


def main():
    verify_score()
    plan=read(LOCK)
    chosen=[x["last"]["selected"] for x in plan["plans"].values()]
    tabs={key:rows(key) for key in ("metrics","paired","cal_actions","paper_actions",
             "cal_coverage","paper_coverage","cal_changes","paper_changes")}
    body=render(tabs,chosen,sha(COMPLETE))
    fp=publish(REPORT/"summary.md",body)
    assert publish(PAGE,body)==fp
    marker=REPORT/"report.json"
    if not marker.exists():
        publish(marker,dict(assessment=sha(COMPLETE),note=str(PAGE),sha256=fp,utc=utc()))
    assert read(marker)["sha256"]==fp
    print("Written",PAGE,fp)


if __name__=="__main__":
    main()
