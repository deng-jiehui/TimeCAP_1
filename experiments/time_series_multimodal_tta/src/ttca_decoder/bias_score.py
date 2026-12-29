"""One outcome snapshot after global lock, followed by aligned paired reports."""
import argparse
from pathlib import Path
import json
from time import monotonic
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import ground_data as gd
from ground_reader import metadata,publish
from ground_score import evaluate,METRICS
from delay_stats import _check
from guard_decode import majority
from eventcap_report import table,fmt,TASK
from bias_diagnostic import diagnose
from bias_pre import U,T,F,FIN
from bias_state import METHODS,EXISTING,TRAINED
from bias_freeze import plan,NAMES,PRIMARY,REPLAY,ba,alt


def blind(out):
    lock=gd.read(out/"lock.json")
    assert gd.sha(out/"protocol.json")==lock["protocol"] and gd.read(out/"protocol.json")==plan(out)
    assert gd.sha(out/"validation.csv")==lock["validation"]
    for key,h in lock["files"].items():
        assert gd.sha(out/key)==h
    all_tasks={}
    for period in [*REPLAY,"archive","transfer"]:
        t={}
        for ds in gd.DS if period=="author" else FIN[1:] if period=="transfer" else FIN:
            with np.load(out/"blind"/period/(ds+".npz")) as z:
                ids,dates=z["ids"],z["dates"]
                pred={k:z[k] for k in NAMES if k in z}
                trace={k[6:]:z[k] for k in z.files if k.startswith("trace_")}
            assert set(pred)==set(NAMES if period in REPLAY else METHODS)
            assert len(ids)==len(set(ids))==len(set(dates))
            k=3 if ds in FIN else 2
            assert all(v.shape==(3,len(ids)) and np.isin(v,np.arange(k)).all() for v in pred.values())
            if ds not in FIN:
                np.testing.assert_array_equal(pred["flat"],pred["no_llm"])
            else:
                for arm in ["flat","instant_flat","no_llm","state","us_flat","logit","lagged_flat","lr"]:
                    p=trace["prob_"+arm]
                    assert p.shape==(3,len(ids),3) and np.isfinite(p).all() and p.min()>=-1e-10
                    np.testing.assert_allclose(p.sum(2),1.,atol=1e-6)
            t[ds]=dict(ids=ids,dates=dates,pred=pred,trace=trace,group=ds.split("_")[0],n_classes=k)
        all_tasks[period]=t
    return all_tasks


def targets(out,all_tasks):
    """Each test source can be opened only here. Replay the sealed outcome snapshot on retries."""
    path=out/"truth.npz"
    if not path.exists():
        truth={}
        for root,tags in [(T,("author","later")),(F,("gap","future"))]:
            r=gd.read(root/"evaluation/receipt.json")
            assert r["lock"]==gd.sha(root/"lock.json")
            p=root/"evaluation/predictions.csv"
            assert r["files"]["predictions.csv"]==gd.sha(p)
            raw=pd.read_csv(p)
            for tag in tags:
                for ds,t in all_tasks[tag].items():
                    part=raw[(raw.dataset==ds)&(raw.period==tag)].set_index("id")
                    assert part.index.is_unique and set(part.index)==set(t["ids"])
                    matched=part.loc[t["ids"]]
                    np.testing.assert_array_equal(matched.date.to_numpy(),t["dates"])
                    for arm in ("no_llm","original","protected","lr","single"):
                        np.testing.assert_array_equal(np.array([json.loads(z) for z in matched[arm]]).T,t["pred"][arm])
                    truth[tag+"_"+ds]=matched.truth.to_numpy(dtype=int)
        for tag,module in [("archive",ba),("transfer",alt)]:
            for ds,t in all_tasks[tag].items():
                with np.load(module.OUT/"inputs"/(ds+".npz")) as z:
                    for k in ["ids","dates"]:
                        np.testing.assert_array_equal(z[k][module.B:],t[k])
                truth[tag+"_"+ds]=module.outcomes(module.OUT,ds,"test")
        publish(path,lambda f:np.savez_compressed(f,**truth))
        metadata(out/"truth.json",dict(lock=gd.sha(out/"lock.json"),targets=gd.sha(path),code=gd.sha(__file__)))
    assert gd.read(out/"truth.json")["lock"]==gd.sha(out/"lock.json")
    assert gd.read(out/"truth.json")["targets"]==gd.sha(path)
    with np.load(path) as z:
        for tag,tasks in all_tasks.items():
            for ds,t in list(tasks.items()):
                t["y"]=z[tag+"_"+ds]
                tasks[ds]=subset(t,np.argsort(t["dates"]))


def subset(t,idx):
    return {**t,**{k:t[k][idx] for k in ("dates","ids","y")},
            **{k:{arm:v[:,idx] for arm,v in t[k].items()} for k in ("pred","trace")}}


def join(tasks):
    first=tasks[0]
    r={**first,**{k:np.concatenate([a[k] for a in tasks]) for k in ("ids","dates","y")},
       **{k:{arm:np.concatenate([a[k][arm] for a in tasks],axis=1)
          for arm in first[k]} for k in ("trace","pred")}}
    assert (r["dates"][1:]>r["dates"][:-1]).all() and len(set(r["ids"]))==len(r["y"])
    return r


def corrections(r):
    for ds,v in r["pairs"].items():
        if ds.startswith("equal"):
            continue
        order=sorted(PRIMARY,key=lambda k:v["flat-"+k]["mcnemar"]["primary"]["p"])
        last=0.
        for i,k in enumerate(order):
            a=v["flat-"+k]["mcnemar"]["primary"]
            last=max(last,min(1.,(len(order)-i)*a["p"]))
            a["holm"]=last


def report(folder,tasks,blocks,title,reps=5000):
    arms=next(iter(tasks.values()))["pred"]
    pairs=[("flat",a) for a in arms if a!="flat"]
    pairs.extend([("instant_flat","no_llm"),("case_grad","no_llm"),("log_grad","logit"),
                  ("lagged_flat","instant_flat"),("state","instant")])
    main={ds:{k:majority(p,t["n_classes"]) for k,p in t["pred"].items()} for ds,t in tasks.items()}
    r=evaluate(tasks,pairs,blocks,reps,2026,gd.SEEDS,main)
    corrections(r)
    _check(r,tasks,main,pairs)
    folder.mkdir(parents=True)
    agg=r["config"]["aggregate"]
    scores,rows=[],[]
    text=[f"# {title}","","[指标](metrics.csv) · [配对比较](pairs.csv) · [逐种子](results.json)","",
          "宏 F1 与平衡准确率用百分制，κ 为原值。可训练模型给出三个训练种子的均值和样本标准差。"
          "逐项差值采用同领域日期同步的 5000 次配对循环时间块抽样，区间为 95% 百分位区间。"
          "天气、金融与医疗的块长为 8、3、1。精确 McNemar 检验三种子多数判决的正确率，三方平局取首个种子。"
          "等权行先对任务求均值，检验按样本合并。校正列仅对预先列明的四项对照使用 Holm 校正。"
          "非金融任务的金融消融保持原案例输出。",""]
    for ds in ([agg] if len(tasks)>1 else [])+list(tasks):
        n=sum(len(t["y"]) for t in tasks.values()) if ds==agg else len(tasks[ds]["y"])
        name="东证指数基金 1308.T" if "1308.T" in title else TASK.get(ds,f"{len(tasks)} 任务等权")
        text+=[f"## {name}，{n} 条","","|方案|宏 F1|κ|平衡准确率|","|---|---:|---:|---:|"]
        for a in ["flat",*[a for a in arms if a!="flat"]]:
            m=r["scores"][ds][a]
            row=dict(dataset=ds,arm=a,name=NAMES[a],n=n)
            cells=[]
            for k in METRICS:
                fixed=a not in TRAINED and a!="adaptive"
                if fixed:
                    assert m[k]["std"]==0
                row.update({k:m[k]["mean"],k+"_sd":None if fixed else m[k]["std"]})
                v=fmt(m,k)
                cells.append(v.split(" ± ")[0] if fixed else v)
            scores.append(row)
            text.append("|"+"|".join([NAMES[a],*cells])+"|")
        text+=["","|比较|宏 F1|κ|平衡准确率|改对 / 改错|精确 p|校正 p|","|---|---:|---:|---:|---:|---:|---:|"]
        for a,b in pairs:
            key=a+"-"+b
            m=r["pairs"][ds][key]
            t=r["pairs"]["pooled" if ds==agg else ds][key]["mcnemar"]["primary"]
            row=dict(dataset=ds,new=a,ref=b,n=n,corrected=t["corrected"],hurt=t["hurt"],p=t["p"],holm=t.get("holm"))
            for k in METRICS:
                row.update({k:m[k]["mean"],k+"_lo":m[k]["ci"][0],k+"_hi":m[k]["ci"][1]})
            rows.append(row)
            text.append("|"+"|".join([NAMES[a]+" − "+NAMES[b],*[fmt(m,k,True) for k in METRICS],
                f"{t['corrected']} / {t['hurt']}",f"{t['p']:.4g}",f"{t['holm']:.4g}" if "holm" in t else "—"])+"|")
    table(folder/"metrics.csv",scores)
    table(folder/"pairs.csv",rows)
    metadata(folder/"results.json",r)
    publish(folder/"REPORT.md",lambda f:f.write(("\n".join(text)+"\n").encode()))
    print(folder.name,[(ds,round(v["flat"]["f1"]["mean"]*100,2)) for ds,v in r["scores"].items()],flush=True)


def evaluate_all(out):
    start=monotonic()
    mixed=blind(out)
    targets(out,mixed)
    blocks=gd.read(out/"protocol.json")["blocks"]
    root=out/"evaluation"
    root.mkdir()
    rows=[]
    for tag,tasks in mixed.items():
        for ds,t in tasks.items():
            for i,(uid,date,y) in enumerate(zip(t["ids"],t["dates"],t["y"],strict=True)):
                rows.append(dict(period=tag,dataset="1308.T" if tag=="transfer" else ds,id=uid,date=date,truth=y,
                    **{k:json.dumps(t["pred"][k][:,i].tolist()) if k in t["pred"] else "" for k in NAMES}))
    table(root/"predictions.csv",rows)
    titles=dict(archive="历史留出",author="原七任务回放",gap="2024 年 1 至 9 月",later="2024 年 10 月至 2025 年 9 月",
                future="2025 年 10 月至 2026 年 9 月",transfer="1308.T 同市场迁移",forward="后续连续 689 个交易日")
    mixed["forward"]={ds:join([mixed[k][ds] for k in REPLAY[1:]]) for ds in FIN}
    for tag,tasks in mixed.items():
        report(root/tag,tasks,blocks,titles[tag])
        fin={ds:t for ds,t in tasks.items() if ds in FIN}
        diagnose(fin,root/tag)
        if tag in ("archive","transfer","forward","author"):
            t=fin[FIN[1]]
            sample={FIN[1]:subset(t,t["trace"]["sessions"][0]==1)}
            report(root/(tag+"_one"),sample,blocks,titles[tag]+"，仅单次东京交易")
    for name,drop in [("clean",["healthcare_mortality"]),("skill",["healthcare_mortality",FIN[0]])]:
        members={ds:t for ds,t in mixed["author"].items() if ds not in drop}
        report(root/name,members,blocks,"排除时间倒序"+("和负对照" if name=="skill" else ""))
    metadata(root/"receipt.json",dict(lock=gd.sha(out/"lock.json"),code=gd.sha(__file__),
        targets=gd.sha(out/"truth.json"),seconds=monotonic()-start,
        files={str(f.relative_to(root)):gd.sha(f) for f in sorted(root.rglob("*")) if f.is_file()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=U)
    evaluate_all(p.parse_args().out)

