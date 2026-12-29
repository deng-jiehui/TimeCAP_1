"""Calibration grid and time-stamped releases. No evaluation labels, no dataset-specific grid."""
from pathlib import Path
from time import monotonic
from itertools import product
from collections import defaultdict
import numpy as np
from study_config import RUN, HERE, SPEC, SEEDS, SOURCE, WINDOWS, sha, read, publish, utc, load_config, digest
from check_base import receipt, stats, cal_labels
from policy_eval import Trial, Engine, NUMERIC, ARMS, PRIMARY, EXTRA
from scores import table

READERS=("joint","direct","local")
LEVELS=(.25,.5,1.,2.)
SCALES=(.25,1.,2.)
BASES=("discovered","confirmed","semantic","control","history")
# Scores can rank architectures on eligible earlier calibration samples only.
CANDIDATES=[dict(arm="trained",reader=r,strength=m,gain=g) for r,m,g in product(READERS,LEVELS,SCALES)]
CANDIDATES +=[dict(arm="automatic",reader=r,strength=m,gain=0.) for r,m in product(READERS,LEVELS)]


def score(y,prob,act):
    v=stats(y,act,prob)
    f1,auc=v[:,0].mean(),v[:,4].mean()
    assert np.isfinite(v).all()
    return dict(f1=float(f1),auroc=float(auc),score=float((f1+auc)/2),f1_sd=float(v[:,0].std(ddof=1)))


def grid(t):
    trial=Trial("cal",t)
    y=cal_labels(t,trial.ids)
    records=[]
    p=np.stack([trial.forecast(**d) for d in CANDIDATES])
    pred=trial.engine.decide(p)
    for i,d in enumerate(CANDIDATES):
        records.append(dict(task=t,index=i,n=len(y),**d,**score(y,p[i],pred[i])))
    for name in BASES:
        p=trial.bg[name]
        a=Engine(trial.bg["warm"],p).decide(p[None])[0]
        records.append(dict(task=t,index=len(records),n=len(y),arm=name,reader="none",strength=0.,
                         gain=0.,**score(y,p,a)))
    return records


def available_tasks(eligible):
    # A single release rule for all questions. Later medical data cannot tune an earlier forecast.
    views=read(RUN/"index/views.json")
    available={}
    for t in eligible:
        with receipt("cal",t) as z:
            # The next scheduled origin plus one second. All three tasks have a further gap
            # of at least a year before a held-out evaluation window.
            nxt=views["cal/"+t]["times"][-1]
            dates=z["dates"].astype("datetime64[D]").astype(int)*86400
            available[t]=max(nxt+1,int(dates[-1])+int(np.diff(dates).max())+1)
    groups={}
    for t in SPEC:
        when=min(views["paper/"+t]["times"])
        valid=tuple(u for u in eligible if available[u]<when)
        assert valid
        groups[t]=valid
    return groups,available


def rank(records,tasks):
    options=[]
    for i in range(len(CANDIDATES)+len(BASES)):
        group=[r for r in records if r["task"] in tasks and r["index"]==i]
        assert len(group)==len(tasks)
        options.append(dict(index=i,arm=group[0]["arm"],
                      **{field:float(np.mean([r[field] for r in group])) for field in ("score","f1","auroc")}))
    # Exact ties follow preregistered order. No inspection of held-out results.
    def best(choices):
        return max(choices,key=lambda v:(v["score"],v["f1"],-v["index"]))
    ai=best(v for v in options if v["arm"]=="trained")
    broad=best(v for v in options if v["arm"]=="automatic")
    base=best(v for v in options if v["arm"] in BASES)
    win=best([ai,broad,base])
    selected=dict(trained="main",automatic="best_auto").get(win["arm"],win["arm"])
    strip=lambda r:{k:v for k,v in CANDIDATES[r["index"]].items() if k!="arm"}
    params=dict(route="trained",event=strip(ai),broad=strip(broad),background=base["arm"],serve=selected)
    return params,dict(agent=ai,automatic=broad,background=base,selected=win,all=options)


def algorithm():
    names=["study_config","audit_fit","background","check_base","queries","discover","effects",
           "observations","trajectories","streams_fit","vectorize","extend_archive","source_checks",
           "verify_sources","corroborate","preference","learn_rules","revise_rules","matched","policy_eval","tune_policy"]
    return {name:sha(HERE/(name+".py")) for name in names}


def proof():
    parents=["config.json","screen.json","index/complete.json","features/complete.json","discovery.json",
             "cal/background/complete.json","cal/contrast/complete.json","cal/verify/complete.json","cal/agree/complete.json",
             "qualification.json"]
    for t in SPEC:
        for stage in ("policy","cal"):
            for kind in ("ask","paths","states","branches"):
                parents.append(f"{stage}/{kind}/{t}.json")
        parents.extend(f"policy/{kind}/{t}.json" for kind in ("heads","early_heads","rules","revision"))
        parents.append(f"policy/rules/{t}_proposal.json")
        parents.append(f"pilot/reader/{t}.json")
    return {p:sha(RUN/p) for p in parents}


def check_lock():
    lock=read(RUN/"lock.json")
    assert lock["algorithm"]==algorithm()
    assert lock["proof"]==proof() and lock["grid"]==sha(RUN/"cal/grid.csv")
    assert lock["arms"]==list(ARMS) and lock["comparisons"]==[list(x) for x in PRIMARY+EXTRA]
    return lock


def run():
    start=monotonic()
    if (RUN/"lock.json").exists():
        print("Verified",len(check_lock()["params"]),"frozen configurations")
        return
    cfg=load_config()
    eligible=read(RUN/"screen.json")["eligible"]
    assert set(eligible)<=set(cfg["eligible"])
    sources=proof()
    groups,when=available_tasks(eligible)
    records=[]
    for t in eligible:
        print(utc(),"calibration",t,flush=True)
        records.extend(grid(t))
    fp=table(RUN/"cal/grid.csv",records)
    params,ranking={},{}
    for tasks in dict.fromkeys(groups.values()):
        p,details=rank(records,tasks)
        print("available",tasks,p,"F1, agent / automatic / best background",
              [round(details[q]["f1"],5) for q in ("agent","automatic","background")],flush=True)
        name=",".join(tasks)
        ranking[name]=details
        for t,v in groups.items():
            if v==tasks:
                params[t]=p
    assert set(params)==set(SPEC)
    publish(RUN/"lock.json",dict(arms=ARMS,primary=PRIMARY,comparisons=PRIMARY+EXTRA,grid=fp,
        eligible=eligible,groups=groups,available=when,params=params,ranking=ranking,
        score="mean(F1, AUROC) over informative mature tasks; fixed arm order breaks exact ties",
        algorithm=algorithm(),proof=sources,block=8,sensitivity=[4,16],draws=20000,
        paper="author historical cohort; labels require a new explicit one-time approval",
        seconds=monotonic()-start,utc=utc()))
    check_lock()


if __name__=="__main__":
    run()
