"""Render the signed outcomes only. No reranking, target access or training."""
from topic_compare import checks,DEST,PRINCIPAL,PAIRED,FACETS,NEW,TOPIC,TERMS,ORDERED
from retrieval_result import RUN,FINAL,TASKS,PRIZE,FIXED,BASIC,primary,names,SEEDS,publish
from pathlib import Path
from math import isfinite
import csv

TASK_NAMES=dict(weather_ny="纽约降雨",weather_sf="旧金山降雨",weather_hs="休斯敦降雨",
   finance_sp500="标普 500",finance_nikkei="日经 225",healthcare_mortality="死亡比例",
   healthcare_positive="流感阳性率",equal7="七项等权",screened="预检通过任务")
LABELS=dict(regular="固定常规背景",auto="自动检索",historical="历史反馈自动检索",cold="未训练自主提问",
   support="只学原文支持",placebo="翻转一半得失偏好",offline="离线学习",impact="持续探索",
   priority="冲突时优先预测",topic="只更新选题",terms="只更新措辞",disabled="停用所有外部修正")
SUFFIX=dict(verified="回答且摘录",answered="回答",cited="摘录",title="仅标题和元数据",content="仅正文增量",
   balanced="原类平衡决策",prose="只检索正文",records="只检索记录",remove_text="屏蔽整条文本",
   remove_records="屏蔽整条记录",static="固定问题选段")
MAIN=("regular","auto","historical","cold","support","placebo","offline","impact",TOPIC,TERMS,ORDERED)


def label(name):
    if name in LABELS:return LABELS[name]
    a,b=name.split("_",1)
    return LABELS[a]+"，"+SUFFIX[b]


def read_rows(path):
    with path.open(encoding="utf8")as f:return list(csv.DictReader(f))


def display(x,m=1,k=3,sign=False):
    if x in ("",None)or not isfinite(float(x)):return "—"
    return format(float(x)*m,("+" if sign else "")+f".{k}f")


def metric(q,tags,task=False):
    rows=["| "+("任务与方法"if task else"方法")+" | 宏 F1 (%) | κ | 平衡准确率 (%) | AUROC | 布里尔损失 ↓ |",
            "|---|---:|---:|---:|---:|---:|"]
    for t,a in tags:
        x=q[t,a]
        name=(TASK_NAMES[t]+" · "if task else "")+label(a)
        values=[]
        for fld,scale,k in (("f1",100,3),("kappa",1,3),("ba",100,2),("auroc",1,3),("brier",1,4)):
            avg=display(x[fld],scale,k)
            sd=display(x[fld+"_sd"],scale,k)
            values.append((avg+" ± "+sd)if sd!="—"else avg)
        rows.append("| "+" | ".join([name,*values])+" |")
    return "\n".join(rows)


def comparison(x,pairs):
    rows=["| 左减右 | 宏 F1 变化，百分点 [95% 区间] | 校正区间 | 纠正 / 损害 | 精确 p | 校正 p |",
           "|---|---:|---:|---:|---:|---:|"]
    for a,b in pairs:
        r=x[a,b]
        def f(k):return display(r[k],100,3,True)
        rows.append(f'| {label(a)} − {label(b)} | {f("f1")} [{f("f1_lo")}, {f("f1_hi")}] | '
           f'[{f("f1_adjusted_lo")}, {f("f1_adjusted_hi")}] | {r["fixes"]} / {r["harms"]} | '
           f'{display(r["mcnemar_p"],1,4)} | {display(r["mcnemar_adjusted"],1,4)} |')
    return "\n".join(rows)


def tables(phase):
    main=FINAL.parent/phase
    table={(v["task"],v["arm"]):v for v in read_rows(main/"metrics.csv")}
    matched={(v["left"],v["right"]):v for v in read_rows(main/"paired.csv")
               if v["task"]=="equal7"and v["block"]=="8"}
    if phase=="later":
        for row in read_rows(DEST/"metrics.csv"):
            key=row["task"],row["arm"]
            if key in table:assert table[key]==row
            table[key]=row
        for row in read_rows(DEST/"paired.csv"):
            if row["task"]!="equal7" or row["block"]!="8":continue
            key=row["left"],row["right"]
            assert key not in matched
            matched[key]=row
    return table,matched


def make():
    checks()
    v,d=tables("later")
    earlier,prior=tables("practice")
    def avg(q,arms):return metric(q,[("equal7",k)for k in arms])
    assert len(v)==9*(len(names("later"))+len(NEW))
    title="# 新闻选题实验的完整消融结果"
    output=[title,
      "全部来自原论文的训练期。后续段 114 个旧拟合时点是本轮的主要比较，较早的 107 个位置单列。"
      "报告三个训练种子的均值 ± 样本标准差。温度为零时同一个基础提问没有重复生成。"
      "某任务未出现全部类别时 AUROC 不定义，包含该项的七项等权 AUROC 也不填零。",
      "## 后续段的主要对照",avg(v,MAIN),"## 同一批后续时点的配对差",
      "按七项等权计算差值。在同一日历上联合重抽时间块 20,000 次，主块长 8。"
      "类别翻转的纠正、损害和精确 McNemar 检验使用三种子多数票，每时点只记一次。"
      "主设计的十三项比较和附加的五项比较分别校正。两组以外的结果只供诊断。",
      comparison(d,primary("later")),"### 分开选择主题、写词，以及解决反馈冲突",comparison(d,PRINCIPAL),
      "主题来自对应模型，措辞根据这个主题续写。完整更新与只改措辞之差反映训练后的措辞模型下选题的影响。"
      "只改选题与未训练自主提问之差反映原措辞模型下选题的影响。"
      "优先预测只对第二轮的有冲突问题交换偏好顺序。",
      "## 逐任务", "### 固定背景、自动检索、未训练提问与持续探索",
      metric(v,[(t,k)for t in TASKS for k in ("regular","auto","historical","cold","impact")],True),
      "### 补充消融",metric(v,[(t,k)for t in TASKS for k in ("support","placebo","offline",*NEW)],True),
      "## 其余干预与负对照",avg(v,[a for a in names("later") if a not in MAIN]),
      "停用外部修正必须与固定常规背景逐个概率相同。只读标题仍保留发布时间、适用期、发布方、地域和类型。"
      "正文增量以标题条件下的概率为参照。屏蔽整条文本时遇到文本便直接退回常规概率。只检索正文会重新选文，"
      "不能把这两种干预混为一谈。原类平衡决策不改变概率，使用既有背景模型的类别决策。",
      "## 早期开发段，另 107 个时点",
      "前期预检已用过这些位置，不作独立验证。两段不合并，也不能用跨段分数之差解释训练贡献。",
      avg(earlier,["regular","auto","historical","cold","impact"]),comparison(prior,primary("practice")),
      "## 对应文件",
      "[后续各任务指标](comparison/later/metrics.csv) · [逐训练种子](comparison/later/seeds.csv) · "
      "[配对区间](comparison/later/paired.csv) · [回退审计](comparison/later/audit.csv) · "
      "[主题与措辞](topic_factor/analysis/factorial.csv) · [补充配对](topic_factor/analysis/paired.csv) · "
      "[补充各任务指标](topic_factor/analysis/metrics.csv) · [前期各任务指标](comparison/practice/metrics.csv)"]
    return "\n\n".join(output)+"\n"


if __name__=="__main__":
    result=make()
    print(publish(RUN/"ablation.md",result))
