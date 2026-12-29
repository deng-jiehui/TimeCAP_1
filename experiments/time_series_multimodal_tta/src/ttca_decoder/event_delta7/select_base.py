"""Choose shared background families on a time split INSIDE the original training prefix."""
from pathlib import Path
from time import monotonic
from collections import defaultdict
import numpy as np
from delta_config import OUT,HOME,PLAN,TASKS,SEEDS,read,sha,check,utc,publish,matrix,time_indices
from background_bank import NAMES
from effects import training
from batch_decision import Engine
from scores import table
from check_base import stats

BASES=OUT/"choice.json"


def summary(y,p,actions):
    v=stats(y,actions,p)
    f1,auc=v[:,[0,4]].mean(axis=0)
    assert np.isfinite(auc) and np.isfinite(f1)
    return dict(f1=float(f1),auroc=float(auc),score=float((f1+auc)/2),
          sd=float(v[:,0].std(ddof=1)),brier=float(.5*np.square(p-np.eye(p.shape[-1])[y]).sum(-1).mean()))


def subset(t,arm,stage):
    z=matrix(stage,t,"background")
    assert tuple(z["arms"])==NAMES
    p=z["p"][NAMES.index(arm)]
    if stage=="policy":
        past=time_indices(t,"learn")
        return p[:,time_indices(t,"check")],p[:,past].mean(0)[-64:]
    return p,z["warm"]


def ranking(records,tasks,ids):
    scores=[]
    for index in ids:
        group=[r for r in records if r["task"] in tasks and r["arm"]==index]
        assert len(group)==len(tasks)>0
        scores.append(dict(arm=index,**{k:float(np.mean([r[k] for r in group]))
                            for k in ("score","f1","auroc","sd","brier")}))
    # Stable tie-break in the declared order. Bias toward the existing baseline on exact ties.
    return max(scores,key=lambda r:(r["score"],r["f1"])),scores


def choose():
    if BASES.exists():
        return verified()
    start=monotonic()
    pre=read(OUT/"screen.json")
    assert pre["file"]==sha(OUT/"screen.csv")
    cfg=check()
    rows=[]
    for t in pre["eligible"]:
        ix=time_indices(t,"check")
        y=training(t,"policy")[ix]
        for a in NAMES:
            p,h=subset(t,a,"policy")
            act=Engine(h,p).decide(p[None])[0]
            score=summary(y,p,act)
            rows.append(dict(task=t,n=len(y),arm=a,**score))
            print(t,a,*(round(score[k]*100,3) for k in ("f1","auroc","score")),flush=True)
    releases={}
    groups={}
    for t in TASKS:
        stamp=cfg["stages"]["cal"][t]["first"]
        avail=tuple(u for u in pre["eligible"] if cfg["stages"]["policy"][u]["mature"]<stamp)
        assert avail
        key=",".join(avail)
        groups[t]=key
        if key not in releases:
            best,grid=ranking(rows,avail,NAMES)
            releases[key]=dict(background=best["arm"],eligible=avail,grid=grid)
            print("release",key,best,flush=True)
    files={t:sha(OUT/"policy/background"/(t+".json")) for t in TASKS}
    publish(BASES,dict(setup=sha(PLAN),screen=sha(OUT/"screen.json"),files=files,groups=groups,
            release=releases,scores=table(OUT/"background_grid.csv",rows),code=sha(Path(__file__)),
            utc=utc(),seconds=monotonic()-start))
    return verified()


def verified():
    d=read(BASES)
    assert d["setup"]==sha(PLAN) and d["screen"]==sha(OUT/"screen.json")
    assert sha(OUT/"background_grid.csv")==d["scores"] and d["code"]==sha(Path(__file__))
    for t in TASKS:
        assert d["files"][t]==sha(OUT/"policy/background"/(t+".json"))
    return d


if __name__=="__main__":
    choose()
