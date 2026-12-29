"""Independent metrics checks, paired tables and retrieval diagnostics from frozen results."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest
import ground_data as gd
from ground_reader import metadata
from eventcap_export import receipts
from eventcap_train import READERS

TASK=dict(weather_hs="休斯敦",weather_ny="纽约",weather_sf="旧金山",finance_sp500="标普500",
          finance_nikkei="日经225",healthcare_positive="流感阳性率",healthcare_mortality="肺炎流感死亡占比",
          equal7="七任务等权")
LABEL=dict(base="原编码器",domain="加领域数值",external="加领域与外部数值",append="直附文本",
           event="事件摘要",joint="事件摘要加领域数值",joint_ext="事件摘要加两组数值",
           reg="领域数值回归",reg_ext="领域与外部数值回归",no_text="去除文本",
           fixed_vote="新编码器配旧票",new_vote="原编码器配新票",vote_base="仅原五例票",
           vote_event="仅事件五例票",vote_append="仅直附五例票")
METRICS=("f1","kappa","ba")
TITLES=("宏 F1","κ","平衡准确率")


def title(arm):
    prefix=""
    if arm.startswith(("qwen_","deepseek_")):
        m,arm=arm.split("_",1)
        prefix="本地·" if m=="qwen" else "DeepSeek·"
    suffix="，单独校准" if arm.endswith("_own") else ""
    return prefix+LABEL[arm.removesuffix("_own")]+suffix


def table(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(m,k,change=False):
    mult,precision=(1,3) if k=="kappa" else (100,2)
    if change:
        a,l,h=[f"{v*mult:+.{precision}f}" for v in [m[k]["mean"],*m[k]["ci"]]]
        return f"{a} [{l}, {h}]"
    return " ± ".join(f"{m[k][j]*mult:.{precision}f}" for j in ("mean","std"))


def verify(out):
    folder=out/"scores"
    for f,h in gd.read(folder/"receipt.json").items():
        assert gd.sha(folder/f)==h
    t=gd.read(folder/"results.json")
    assert gd.sha(out/"lock.json")==t["lock"]
    for f,h in gd.read(out/"lock.json")["frozen"].items():
        assert gd.sha(out/"blind"/f)==h
    for ds in gd.DS:
        k=t["config"]["tasks"][ds]["counts"]
        with np.load(out/"blind"/(ds+".npz")) as z,np.load(folder/(ds+".npz")) as q:
            np.testing.assert_array_equal(z["ids"],q["ids"])
            y=q["y"]
            assert len(set(q["ids"]))==len(y)
            np.testing.assert_array_equal(np.bincount(y,minlength=len(k)),k)
            for arm,r in t["scores"][ds].items():
                np.testing.assert_array_equal(softmax(z[arm].astype(float),axis=2).mean(0).argmax(1),q[arm])
                ms=[gd.metrics(y,p,len(k)) for p in z[arm].argmax(2)]
                for j,name in zip(METRICS,["macro_f1","kappa","balanced_accuracy"]):
                    np.testing.assert_allclose([v[name] for v in ms],r[j]["seeds"],atol=1e-12)
            for pair,r in t["pairs"][ds].items():
                a,b=pair.split("-")
                good=int(((q[a]==y)&(q[b]!=y)).sum())
                bad=int(((q[b]==y)&(q[a]!=y)).sum())
                m=r["mcnemar"]["primary"]
                assert m["corrected"]==good and m["hurt"]==bad
                assert m["p"]==(binomtest(good,good+bad).pvalue if good+bad else 1.)
    for arm,r in t["scores"]["equal7"].items():
        for j in METRICS:
            np.testing.assert_allclose(r[j]["seeds"],np.mean([t["scores"][d][arm][j]["seeds"]
                                      for d in gd.DS],axis=0),atol=1e-12)
    return t


def report(out):
    data=verify(out)
    plan=gd.read(out/"plan.json")
    target=out/"tables"
    target.mkdir()
    primary=["-".join(p) for p in plan["primary"]]
    extra=["event-base","event-domain","event-append","event-external","joint-domain",
           "joint_ext-external","event-reg","reg_ext-reg","base-no_text"]
    for m in READERS:
        extra.extend([m+"_event-event",m+"_fixed_vote-"+m+"_base",m+"_event-"+m+"_fixed_vote",
                      m+"_vote_event-"+m+"_vote_base",m+"_event_own-"+m+"_domain_own",
                      m+"_event_own-"+m+"_append_own",m+"_event-reg_ext",m+"_event-reg"])
    extra.extend(["deepseek_base-qwen_base","deepseek_event-qwen_event","deepseek_vote_event-qwen_vote_event"])
    scores,pairs,diag,skills=[],[],[],[]
    lines=["# 七任务重训和五例投票结果","",
        "宏 F1 和平衡准确率用百分制，κ 为原值。先按任务计分，再按任务等权。均值与标准差来自三个编码器训练种子，"
        "含投票的结果也保留各次训练对应的检索差异。温度为零的读者对每个不同提示只生成一次。","",
        "差值均为前者减后者，区间来自 5,000 次同领域日期同步的配对时间块抽样。精确 McNemar 检验用三个训练模型的平均概率判断。"
        "等权行的检验合并样本对错，和等权宏 F1 的估计对象不同。仅主比较的合并检验做 Holm 校正。","",
        "[所有指标](metrics.csv) · [所有对照与区间](pairs.csv) · [校准期基础技能](calibration.csv) · [近邻和投票变化](retrieval.csv)",""]
    for ds in gd.DS:
        r=gd.read(out/"blind"/(ds+".json"))
        for arm,v in r["skill"].items():
            skills.append(dict(task=ds,arm=arm,**v))
        for m in READERS:
            p=r["changes"][m]
            diag.append(dict(task=ds,reader=m,shared_top5=r["overlap"]["event"]["shared"],
                same_top1=r["overlap"]["event"]["same_top"],changes=p["changed"],n=p["total"],
                fraction=p["changed"]/p["total"],weight=r["weights"][m]["base"],
                own_weight=r["weights"][m]["event"],block=r["block"]))
    lines+=["## 检索和票权","",
            "| 任务 | 新旧前五重合数 | 首位一致率 | DeepSeek 改票率 | 本地改票率 | DeepSeek 权重 | 本地权重 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r,s in zip(diag[::2],diag[1::2]):
        lines+=[f"| {TASK[r['task']]} | {r['shared_top5']:.2f} | {r['same_top1']:.1%} | "
                f"{r['fraction']:.1%} | {s['fraction']:.1%} | {r['weight']:.1f} | {s['weight']:.1f} |"]
    lines+=["","改票率按同一种子、同一天配对，权重为原版校准所得。各任务的数值分支沿用原版或相应事件摘要的五例票。",""]
    for ds in ("equal7",*gd.DS):
        estimates=data["scores"][ds]
        count="共 "+str(sum(r["n"] for r in data["config"]["tasks"].values()))+" 条" if ds=="equal7" else (
               "各类实际数 "+str(data["config"]["tasks"][ds]["counts"]))
        lines+=[f"## {TASK[ds]}，{count}","","| 条件 | 宏 F1 | κ | 平衡准确率 |","|---|---:|---:|---:|"]
        for name,r in estimates.items():
            v=dict(dataset=ds,method=name,description=title(name))
            for k in METRICS:
                v.update({k:r[k]["mean"],k+"_sd":r[k]["std"],k+"_seeds":r[k]["seeds"]})
            scores.append(v)
            if not name.endswith("_own") or name.endswith("event_own"):
                lines+=["| "+" | ".join([title(name),*[fmt(r,k) for k in METRICS]])+" |"]
        lines+=["","| 对照 | 宏 F1 差及区间 | κ 差及区间 | 平衡准确率差及区间 | 改对 / 改错 | 精确 p | 校正 p |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for key in dict.fromkeys(primary+extra+list(data["pairs"][ds])):
            r=data["pairs"][ds][key]
            a,b=key.split("-")
            m=data["pairs"]["pooled" if ds=="equal7" else ds][key]["mcnemar"]["primary"]
            row=dict(dataset=ds,new=a,reference=b,corrected=m["corrected"],hurt=m["hurt"],
                     p=m["p"],holm=m.get("holm_p"))
            for k in METRICS:
                row.update({k:r[k]["mean"],k+"_sd":r[k]["std"],k+"_lo":r[k]["ci"][0],k+"_hi":r[k]["ci"][1]})
            pairs.append(row)
            if key in primary or (ds=="equal7" and key in extra):
                lines+=["| "+" | ".join([title(a)+" − "+title(b),*[fmt(r,k,True) for k in METRICS],
                    f"{m['corrected']} / {m['hurt']}",f"{m['p']:.4g}",f"{m['holm_p']:.4g}" if "holm_p" in m else ""])+" |"]
        lines+=[""]
    for k,rows in zip(["metrics","pairs","calibration","retrieval"],[scores,pairs,skills,diag]):
        table(target/(k+".csv"),rows)
    (target/"REPORT.md").write_text("\n".join(lines))
    metadata(target/"audit.json",dict(verified=gd.sha(out/"scores/results.json"),votes=receipts(out/"votes"),
              summaries=gd.read(out/"corpus/manifest.json")["usage"],files={f.name:gd.sha(f) for f in target.iterdir()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.verify:
        verify(a.out)
        print("verified")
    else:
        report(a.out)

