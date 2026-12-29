"""Compact route summaries from frozen logs. Does not access outcomes."""
from argparse import ArgumentParser
import csv
from study_config import RUN,SEEDS,SPEC,TOTAL,read,publish,sha
from report_tables import TASK


def rows_at(path,stamp):
    assert sha(path)==stamp
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def render(stage):
    base=RUN/stage/"predictions"
    ext=RUN/"supplement"/stage
    stamp=read(base/"frozen.json")
    extra=read(ext/"frozen.json")
    rec=read(ext/"execution.json")
    assert rec["original"]==extra["original"]==sha(base/"frozen.json")
    assert rec["extended"]==sha(ext/"frozen.json")
    def table(name):
        return rows_at(base/name,stamp["reports"][name])
    coverage=table("coverage.csv")
    actions=[r for r in table("actions.csv") if r["arm"]=="main"]
    audit=rows_at(ext/"execution.csv",rec["data"])
    assert len(actions)==len(audit)==len(SPEC)*len(SEEDS)
    tasks=tuple(SPEC)+("total",)
    sets={t:{t} if t!="total" else set(SPEC) for t in tasks}
    title="顺序校准" if stage=="cal" else "原论文历史目标"
    lines=[f"# {title}的搜索执行核查","",f"{TOTAL[stage]:,} 个时点，{len(stamp['arms'])+9} 组，"
        f"{len(SEEDS)} 个训练种子。只使用搜索记录和已冻结预测，不需要真实结果。",
        "","## 一　模型写出的首问","",
        "每个时点只记一次。目录无候选时不发问。首问命中不代表策略最后决定采用它。",""]
    def block(rows,keys,titles,divisor):
        output={}
        lines.append("| 任务 | "+" | ".join(titles)+" |")
        lines.append("|---|"+"---:|"*len(keys))
        assert len(keys)==len(titles)
        for t in tasks:
            found=[r for r in rows if r["task"] in sets[t]]
            assert len(found)==len(sets[t])*divisor
            x={k:sum(int(r[k]) for r in found)/divisor for k in keys}
            output[t]=x
            fmt=lambda v:str(int(v)) if v==int(v) else f"{v:.1f}"
            lines.append("| "+TASK.get(t,"合计")+" | "+" | ".join(fmt(x[k]) for k in keys)+" |")
        assert output["total"]["n"]==TOTAL[stage]
        lines.append("")
        return output
    cov=block(coverage,["n","empty","stop","format","scope","miss","hit"],
           ["时点","无候选","停止","格式错","范围错","未命中","命中"],1)
    lines+=["## 二　训练两轮后实际执行的动作","",
       "以下按三个训练种子平均。定向、宽搜与直接放弃三项互斥。直接放弃包括无候选。"
       "失败是选择定向首问后发生的格式错误、范围错误或未命中。查细节与查反证只在首篇命中后发生。",""]
    act=block(actions,["n","chose_stop","chose_broad","target_plan","target_hit","target_stop","target_failed",
               "target_format","chose_detail","chose_challenge","no_document","missing_prediction"],
           ["时点","直接放弃","宽搜","定向","定向命中","定向停止","定向失败","其中格式错",
            "查细节","查反证","无材料","缺预测"],len(SEEDS))
    lines+=["## 三　从读到材料到改变类别","",
       "有方向是指至少一篇材料的 9B 最高分类不是「无证据」。不同材料和不同预测均以自动检索为参照。"
       "最后两列以无事件为参照。类别经过滚动分配，即使当日概率相同，也可能受先前动作影响。",""]
    eff=block(audit,["n","docs","auto_docs","returned","neutral_only","supported","different_auto",
           "different_auto_prediction","different_base_prediction","guard_vs_base"],
           ["时点","实际篇数","自动篇数","有材料","全中性","有方向","不同材料","不同预测",
            "搜索改类","保守版改类"],len(SEEDS))
    for t in tasks:
        c,r,s=cov[t],act[t],eff[t]
        assert sum(c.values())==2*c["n"]
        assert abs(r["target_hit"]+r["target_failed"]+r["target_stop"]-r["target_plan"])<1.e-8
        assert abs(r["chose_stop"]+r["chose_broad"]+r["target_plan"]-r["n"])<1.e-8
        assert abs(s["neutral_only"]+s["supported"]-s["returned"])<1.e-8
        assert abs(r["no_document"]+s["returned"]-r["n"])<1.e-8
        assert not r["missing_prediction"]
    lines+=["无材料时原样采用背景概率，格式错误不会触发补搜。以上是部署路径的读取量，"
          "离线实验还为各对照计算了备选路径，实际运行耗时不能用篇数直接推算。","",
          f"[逐种子动作](../{stage}/predictions/actions.csv) · [执行明细](../supplement/{stage}/execution.csv)"
          f" · [任意结果下的差值边界]({stage}_bounds.md)"]
    publish(RUN/"review"/(stage+"_execution.md"),"\n".join(lines)+"\n")
    print(stage,act["total"],eff["total"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=("cal","paper"))
    render(parser.parse_args().stage)
