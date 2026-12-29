"""Separate, non-overwriting registration for the neutral-evidence diagnostic."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from time import monotonic
import numpy as np
from reject import LOCATION,NAMES,PAIRS,STRENGTHS,READERS,PROFILES,Safe,fit
from study_config import RUN,HERE,SPEC,TOTAL,SEEDS,sha,read,publish,save_npz,utc
from check_base import cal_labels
from tune_policy import check_lock,score
from scores import table
from freeze_results import checked

OPTIONS=[dict(reader=a,strength=b) for a,b in product(READERS,STRENGTHS)]
PLAN=LOCATION/"design.json"


def screen(t):
    s=Safe(t,"cal")
    y=cal_labels(t,s.ids)
    v=[]
    for action in ("main","automatic"):
        for i,opt in enumerate(OPTIONS):
            p,amount,weight=s.posterior(action,profile="bounded",**opt)
            v.append((action,i,p,int((weight>0).sum())))
    v.append(("base",-1,s.prior,0))
    acts=s.engine.decide(np.stack([r[2] for r in v]))
    return [dict(task=t,arm=a,index=i,active=active,**score(y,p,acts[j]))
            for j,(a,i,p,active) in enumerate(v)]


def select(rows,eligible):
    values={}
    for act in ("main","automatic","base"):
        choices=[]
        for i in ([-1] if act=="base" else range(len(OPTIONS))):
            group=[r for r in rows if r["arm"]==act and r["task"] in eligible and r["index"]==i]
            assert len(group)==len(eligible)
            choices.append(dict(option=i,**{k:float(np.mean([r[k] for r in group]))
                                for k in ("score","f1","auroc")}))
        values[act]=max(choices,key=lambda d:(d["score"],d["f1"],-d["option"]))
    arm=max(("base","automatic","main"),key=lambda a:(values[a]["score"],values[a]["f1"]))
    return dict(event=OPTIONS[values["main"]["option"]],auto=OPTIONS[values["automatic"]["option"]],
                serve=dict(main="guard",automatic="guard_auto_tuned",base="discovered")[arm],
                summary=values)


def fingerprints():
    return {f:sha(HERE/(f+".py")) for f in ("supplement","reject")}


def register():
    start=monotonic()
    lock=check_lock()
    if PLAN.exists():
        verify()
        return
    for t in SPEC:
        fit(t)
    assert (RUN/"cal/assessment/complete.json").is_file()
    assert not (RUN/"paper/assessment").exists()
    rows=[]
    for t in lock["eligible"]:
        rows.extend(screen(t))
    grid=table(LOCATION/"grid.csv",rows)
    params={t:select(rows,tasks) for t,tasks in lock["groups"].items()}
    print("calibrated",params["weather_hs"],params["healthcare_positive"],flush=True)
    publish(PLAN,dict(stage="exploratory after calibration only",lock=sha(RUN/"lock.json"),
        previous=sha(RUN/"cal/assessment/complete.json"),params=params,arms=NAMES,pairs=PAIRS,grid=grid,
        earlier={t:sha(LOCATION/"models"/(t+".json")) for t in SPEC},
        code=fingerprints(),utc=utc(),seconds=monotonic()-start))
    verify()


def verify():
    cfg=read(PLAN)
    assert cfg["code"]==fingerprints() and cfg["lock"]==sha(RUN/"lock.json")
    assert cfg["grid"]==sha(LOCATION/"grid.csv")
    assert cfg["previous"]==sha(RUN/"cal/assessment/complete.json")
    assert tuple(cfg["arms"])==NAMES and cfg["pairs"]==[list(x) for x in PAIRS]
    assert all(sha(LOCATION/"models"/(t+".json"))==cfg["earlier"][t] for t in SPEC)
    return cfg


def one(stage,t,params):
    start=monotonic()
    folder=LOCATION/stage
    f=folder/(t+".npz")
    note=f.with_suffix(".json")
    if note.exists():
        assert read(note)["data"]==sha(f)
        return sha(note)
    s=Safe(t,stage)
    variants=[("main","event","bounded"),("automatic","event","bounded"),
              ("automatic","auto","bounded"),("raw","event","bounded"),("blind","event","bounded"),
              ("matched","event","bounded"),("main","event","fixed"),("first","event","bounded")]
    detail={}
    probs={}
    for key,(a,opt,mode) in zip(NAMES[:-1],variants,strict=True):
        p,count,step=s.posterior(a,profile=mode,**params[opt])
        probs[key]=p
        changed=(np.abs(p-s.prior).max(-1)>1.e-12)
        detail[key]=dict(directional=(count>0).sum(1).tolist(),accepted=(step>0).sum(1).tolist(),
                         changed=changed.sum(1).tolist(),mean_weight=step.mean(1).tolist())
    serve=params["serve"]
    probs["guard_serve"]=s.prior if serve=="discovered" else probs[serve]
    assert tuple(probs)==NAMES
    bank=np.stack(list(probs.values()))
    act=s.engine.decide(bank)
    s.engine.validate(bank[0],act[0])
    fp=save_npz(f,ids=s.ids,dates=s.dates,p=bank,pred=act,arms=NAMES,seeds=SEEDS)
    publish(note,dict(task=t,n=len(s.ids),data=fp,base=sha(RUN/stage/"predictions"/(t+".json")),
            design=sha(PLAN),stats=detail,seconds=monotonic()-start,utc=utc()))
    print(stage,t,"used",detail["guard"]["changed"],flush=True)
    return sha(note)


def freeze(stage):
    now=monotonic()
    cfg=verify()
    checked(stage)
    files={t:one(stage,t,cfg["params"][t]) for t in SPEC}
    dest=LOCATION/stage/"frozen.json"
    if not dest.exists():
        publish(dest,dict(files=files,targets=TOTAL[stage],design=sha(PLAN),
                original=sha(RUN/stage/"predictions/frozen.json"),seconds=monotonic()-now,utc=utc()))
    combined(stage)


def combined(stage):
    verify()
    bank=checked(stage)
    folder=LOCATION/stage
    rec=read(folder/"frozen.json")
    assert rec["design"]==sha(PLAN) and rec["original"]==sha(RUN/stage/"predictions/frozen.json")
    for t,z in bank.items():
        f=folder/(t+".npz")
        note=f.with_suffix(".json")
        assert rec["files"][t]==sha(note) and read(note)["data"]==sha(f)
        assert read(note)["base"]==sha(RUN/stage/"predictions"/(t+".json"))
        with np.load(f,allow_pickle=False) as m:
            for k in ("ids","dates","seeds"):
                np.testing.assert_array_equal(m[k],z[k])
            assert tuple(m["arms"])==NAMES
            assert np.isfinite(m["p"]).all() and (m["p"]>=0).all()
            np.testing.assert_allclose(m["p"].sum(-1),1.,rtol=0,atol=1.e-10)
            for field in ("arms","p","pred"):
                z[field]=np.concatenate([z[field],m[field]],axis=0)
    return bank


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["cal","paper"])
    a=ap.parse_args()
    if a.stage=="cal":
        register()
    freeze(a.stage)
