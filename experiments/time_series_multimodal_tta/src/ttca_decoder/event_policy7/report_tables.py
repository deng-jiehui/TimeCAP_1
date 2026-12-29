"""Render verified summaries from frozen CSVs. Never reads labels."""
from argparse import ArgumentParser
from pathlib import Path
import csv
from io import StringIO
from study_config import RUN, SPEC, SEEDS, TOTAL, read, sha, publish
from policy_eval import ARMS, PRIMARY, EXTRA
from reject import LOCATION,NAMES,PAIRS

DISPLAY={
 "no_summary":"仅序列统计，无摘要","history":"历史与摘要","control":"程序选两路常规资料",
 "semantic":"9B 首次推荐两路","discovered":"训练选两路，无事件","proposals":"读取全部提名",
 "all":"读取全部可用常规资料","mask_fields":"屏蔽程序选中的字段","mask_products":"屏蔽程序选中的产品类型",
 "verified":"逐一核验产品","verified_removed":"逐一核验并屏蔽同类","confirmed":"提名与单项核验取交集",
 "confirmed_removed":"交集并屏蔽同类","automatic":"自动检索","first":"只执行具体首问",
 "raw_targeted":"未训练，限定具体搜索","targeted":"已训练，限定具体搜索","raw":"未训练的搜索策略",
 "blind":"追问前遮住首篇正文","no_rule":"关闭已确认规律","candidate_rule":"强制使用候选条件",
 "revised":"使用修订的拒绝规则","first_update":"仅第一轮更新","broad_only":"保留停止，其他改用宽搜",
 "no_broad":"保留停止，其他改用具体搜索","no_entry_update":"不更新首次决策","no_follow_update":"不更新追问决策",
 "matched_auto":"逐例等篇数的自动检索","best_auto":"独立校准的自动检索","main":"两轮训练的自主搜索",
 "chosen_base":"校准选出的背景方案","serve":"校准选择的部署方案","max_base":"无事件，直接取最大概率",
 "max_main":"自主搜索，直接取最大概率","guard":"自主搜索，拒绝中性材料并估计权重",
 "guard_auto":"自动检索，同样拒绝与加权","guard_auto_tuned":"拒绝与加权，自动检索独立校准",
 "guard_raw":"拒绝与加权，未训练的搜索","guard_blind":"拒绝与加权，首篇正文遮蔽",
 "guard_equal":"拒绝与加权，等篇数自动","guard_fixed":"仅拒绝中性，不学权重",
 "guard_first":"拒绝与加权，仅具体首问","guard_serve":"拒绝与加权，按校准选择方案"}
TASK=dict(zip(SPEC,["纽约","旧金山","休斯敦","标普 500","日经 225","肺炎和流感死亡占比","流感阳性率"],strict=True))
TASK["equal7"]="七项等权"
ORDER=tuple(DISPLAY)
assert set(ORDER)==set(ARMS+NAMES)


def load(stage,kind):
    rows=[]
    for folder in ([RUN/"cal/assessment",LOCATION/"cal/assessment"] if stage=="cal" else [RUN/"paper/assessment"]):
        record=read(folder/"complete.json")
        f=folder/(kind+".csv")
        assert sha(f)==record["files"][f.name] and record["targets"]==TOTAL[stage]
        with f.open(encoding="utf-8-sig") as src:
            rows.extend(csv.DictReader(src))
    return rows


def number(v,rate=100,sign=False):
    if v in (None,""):
        return "不可估计"
    return format(float(v)*rate,"+.3f" if sign else ".3f")


def tab(rows):
    buf=StringIO(newline="")
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerows(rows)
    return "\ufeff"+buf.getvalue()


def comparison(m,refs):
    """Display prespecified roles in a fixed order, never pick by test score."""
    assert set(refs)==set(m)
    lines=["## 与原论文表 2 的比较","",
           "下表按预先固定的用途展示结果。主研究组是两轮训练的自主搜索，部署组使用当时可用的校准信号。"
           "拒绝与加权组属于探索性结果。原论文各项仅给出三位小数，差值在 ±0.05 个百分点内可能受舍入影响。"
           "原文只有表值可供此处比较，不能构成逐样本检验。"
           "[原文表 2](https://arxiv.org/pdf/2502.11418#page=6)","",
           "| 组别 | 宏 F1 | 对论文差值 | AUROC | 对论文差值 |",
           "|---|---:|---:|---:|---:|"]
    for a in ("main","serve","chosen_base","discovered","automatic","guard","guard_auto"):
        x=m["equal7",a]
        ref=refs["equal7",a]
        for k in ("f1","auroc"):
            assert abs(float(x[k])-float(ref[k+"_reference"])-float(ref[k+"_delta"]))<1.e-10
        lines.append(f'| {DISPLAY[a]} | {number(x["f1"])} | {number(ref["f1_delta"],sign=True)} '
                     f'| {number(x["auroc"])} | {number(ref["auroc_delta"],sign=True)} |')
    lines+=["","| 任务 | 论文 F1 | 完整搜索 | 差值 | 锁定部署 | 固定背景 | 保守自主 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for t in (*SPEC,"equal7"):
        ref=refs[t,"main"]
        lines.append("| "+" | ".join([TASK[t],number(ref["f1_reference"]),number(m[t,"main"]["f1"]),
            number(ref["f1_delta"],sign=True),*[number(m[t,a]["f1"]) for a in ("serve","chosen_base","guard")]])+" |")
    return lines+[""]


def report(stage):
    dest=RUN/"review"
    m={(q["task"],q["arm"]):q for q in load(stage,"metrics")}
    r={(q["task"],q["left"],q["right"],int(q["block"])):q for q in load(stage,"paired")}
    assert len(m)==8*len(ORDER) and len(r)==8*3*len(PRIMARY+EXTRA+PAIRS)
    title="顺序校准" if stage=="cal" else "原论文目标历史复核"
    intro=("本段参与过选型，区间只描述这批数据的抽样不确定性。不能据此宣布超过原论文。" if stage=="cal"
           else "这些目标在既有研究中使用过。此次是在所有预测冻结后进行的统一历史复核。")
    lines=[f"# {title}的分项结果","",f"{TOTAL[stage]:,} 个时点，全部七项。{intro}",
        "","各任务先取三个训练种子的均值，再按七项等权。± 表示三个训练种子的样本标准差。"
        "F1、平衡准确率和 AUROC 为百分数，κ 为原值。区间来自 20,000 次配对时间块重抽样，主块长为 8。",
        "","## 一　用最少的对照判断增益来自哪里","",
        "| 问题 | 左组 | 右组 | 宏 F1 差值（百分点） | 95% 区间 | 改对 / 改错 | 精确 p |",
        "|---|---|---|---:|---:|---:|---:|"]
    if stage=="paper":
        refs={(q["task"],q["arm"]):q for q in load(stage,"published")}
        lines[6:6]=comparison(m,refs)
    compare=[("发现常规资料","discovered","control"),("有无外部事件","main","discovered"),
             ("是否优于自动检索","main","automatic"),("等实际篇数","main","matched_auto"),
             ("追问需要正文吗","main","blind"),("两轮训练","main","raw"),
             ("第二次更新","main","first_update"),("已确认规律","main","no_rule"),
             ("探索性修订","revised","no_rule"),("探索性拒绝与加权","guard","main"),
             ("拒绝后有无外部事件","guard","discovered"),("拒绝后检索方式","guard","guard_auto"),
             ("拒绝后遮蔽正文","guard","guard_blind"),("拒绝后估计权重","guard","guard_fixed")]
    for label,a,b in compare:
        q=r["equal7",a,b,8]
        lines.append(f'| {label} | {DISPLAY[a]} | {DISPLAY[b]} | {number(q["f1"],sign=True)} | '
            f'[{number(q["f1_lo"])}, {number(q["f1_hi"])}] | {q["fixes"]} / {q["harms"]} | {float(q["mcnemar_p"]):.4g} |')
    lines+=["","上表均为左减右。改对、改错与精确 McNemar 检验采用三个种子的多数票，"
         "检验的是逐例对错。F1 差值由三个种子分别计算，不可用改对数减改错数反推。"
         "正文仅在追问决策中遮蔽。原始搜索、资料来源、发布时间和最终证据读取均保留。"
         "9 组拒绝与加权方案是看到首次校准结果后增加的独立探索。","","## 二　完整消融",""]
    wide=[["任务","样本数","方案","标识","宏F1 (%)","种子标准差","95%下界","95%上界","κ","平衡准确率 (%)","准确率 (%)","AUROC (%)"]]
    for t in ("equal7",*SPEC):
        lines.extend([f'### {TASK[t]}（{m[t,"main"]["n"]}）',"",
          "| 方案 | 宏 F1 ± 标准差 | 95% 区间 | κ | 平衡准确率 | AUROC |",
          "|---|---:|---:|---:|---:|---:|"])
        for k in ORDER:
            x=m[t,k]
            row=[TASK[t],x["n"],DISPLAY[k],k]+[number(x[q],1 if q=="kappa" else 100)
                for q in ("f1","f1_sd","f1_lo","f1_hi","kappa","ba","accuracy","auroc")]
            wide.append(row)
            lines.append(f"| {row[2]} | {row[4]} ± {row[5]} | [{row[6]}, {row[7]}] | {row[8]} | {row[9]} | {row[11]} |")
        lines.append("")
    paired=[["任务","样本数","左组","右组","时间块","差值（百分点）","95%下界","95%上界","校正下界","校正上界",
             "改对","改错","精确p","校正p","预设主要比较"]]
    for t in ("equal7",*SPEC):
        for block in (8,4,16):
            for a,b in PRIMARY+EXTRA+PAIRS:
                x=r[t,a,b,block]
                paired.append([TASK[t],x["n"],DISPLAY[a],DISPLAY[b],block]+
                      [number(x[k]) for k in ("f1","f1_lo","f1_hi","f1_adjusted_lo","f1_adjusted_hi")]+
                      [x[k] for k in ("fixes","harms","mcnemar_p","p_bonferroni","primary")])
    lines+=["## 三　怎样读结果","",
           "表中的无摘要组使用本项目的时序统计预测器，不能当成 9B 直接读原始序列的成绩。"
           "训练选两路是所有外部事件比较共享的前置预测。首问、自动检索与受限具体搜索保留相同的截止时间和候选库。"
           "等篇数组逐例读取与训练后方案相同数量的材料，未强行截到相同词数。三个训练种子复用同一批确定性生成。"
           "部分组可能给出相同预测，不能当成独立证据。",
           "",f"[中文汇总表]({stage}_metrics.csv) · [所有配对及块长]({stage}_paired.csv)"]
    output={stage+"_metrics.csv":tab(wide),stage+"_paired.csv":tab(paired),stage+".md":"\n".join(lines)+"\n"}
    for file,value in output.items():
        publish(dest/file,value)
    print(stage,len(wide)-1,len(paired)-1,dest)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=("cal","paper"))
    report(ap.parse_args().stage)
