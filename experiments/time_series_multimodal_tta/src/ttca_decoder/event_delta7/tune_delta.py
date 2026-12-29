"""A shared, time-released policy. Rank only on inner eligible calibration origins."""
from itertools import product
from time import monotonic
from pathlib import Path
import numpy as np
from delta_config import (OUT,HOME,PLAN,TASKS,SEEDS,read,sha,publish,time_indices,utc,digest)
from delta_protocol import DESIGN,ensure
from prior_adjust import confirmed,ADJUST
from select_base import verified,summary,ranking
from effects import training
from delta_trial import Trial,train,READERS
from scores import table

TUNED=OUT/"strategy.json"
LEVELS=(.5,1.,1.5)
MODES=("agent","automatic","proposal","open")
OPTIONS={"base":dict(mode="base",reader="literal",strength=0.)}
OPTIONS.update({f"{m}/{r}/{scale:g}":dict(mode=m,reader=r,strength=scale)
            for m,r,scale in product(MODES,READERS,LEVELS)})
SOURCES=("delta_trial.py","response_model.py","prior_adjust.py","tune_delta.py")


def verify_tuning():
    t=read(TUNED)
    assert t["inputs"]==sha(DESIGN) and t["prior"]==sha(ADJUST)
    assert t["results"]==sha(OUT/"inner_grid.csv")
    assert all(sha(HOME/k)==t["code"][k] for k in SOURCES)
    assert all(sha(OUT/"policy/inner_heads"/(k+".json"))==fp for k,fp in t["fit"].items())
    return t


def grid(t,adjustment):
    train(t,"learn")
    trial=Trial(t,"policy",adjustment)
    y=training(t,"policy")[time_indices(t,"check")]
    p=np.stack([trial.issue(**opt)[0] for opt in OPTIONS.values()])
    h=trial.engine.decide(p)
    return [dict(task=t,n=len(y),arm=label,**summary(y,q,acts))
            for label,q,acts in zip(OPTIONS,p,h,strict=True)]


def choose():
    if TUNED.exists():
        return verify_tuning()
    start=monotonic()
    ensure()
    cfg=verified()
    adj=confirmed()
    usable=read(OUT/"screen.json")["eligible"]
    rows=[]
    # For every time release, all methods see the same training-only calibration transform.
    names=sorted(set(d["name"] for d in adj.values()))
    for name in names:
        for t in usable:
            for r in grid(t,name):
                rows.append(dict(adjustment=name,**r))
    releases={}
    groups=cfg["groups"]
    for tag,r in cfg["release"].items():
        name=adj[tag]["name"]
        source=[z for z in rows if z["adjustment"]==name]
        path={}
        best={}
        sets={"baseline":("base",),"agent":("agent",),"best_auto":("automatic",),
              "best_raw":("proposal","open"),"serve":("base",*MODES)}
        for label,methods in sets.items():
            allowed=[i for i,options in OPTIONS.items() if options["mode"] in methods]
            record,_=ranking(source,r["eligible"],allowed)
            best[label]=record
            path[label]=OPTIONS[record["arm"]]
            print(tag,label,record["arm"],*[round(record[k]*100,4) for k in ("f1","auroc","score")])
        releases[tag]=dict(eligible=r["eligible"],adjustment=name,settings=path,training=best)
    publish(TUNED,dict(inputs=sha(DESIGN),prior=sha(ADJUST),code={k:sha(HOME/k) for k in SOURCES},
         fit={t:sha(OUT/"policy/inner_heads"/(t+".json")) for t in usable},
         results=table(OUT/"inner_grid.csv",rows),eligible=usable,groups=groups,release=releases,
         grid=OPTIONS,criterion="equal eligible mean of (F1+AUROC)/2, F1, declared order",
         seconds=monotonic()-start,utc=utc()))
    return verify_tuning()


if __name__=="__main__":
    choose()
