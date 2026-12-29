"""Freeze label-free forecasts. No scoring or tuning entry point."""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import numpy as np
from delta_config import (HOME,OUT,PLAN,LOCK,TASKS,SPEC,COUNTS,SEEDS,read,digest,sha,publish,utc,check,
                         checkpoint,matrix,seal,old)
from lock_delta import METHODS,verify
from delta_trial import Trial
import choose_credit
import replace_second
import conditional_news
import budgeted_search
import stop_controls
from timecap_votes import ARMS as COMPARATORS
from freeze_results import native_order

ISSUE=OUT/"issue_manifest.json"
CURRENT=OUT/"issue_checked.json"
POST=("stop_controls.py","issue_delta.py")
STAGES=("cal","paper")


def manifest():
    cfg=verify()
    if not ISSUE.exists():
        publish(ISSUE,dict(lock=sha(LOCK),code={name:sha(HOME/name) for name in POST},
                scope=["frozen 1782 predictions, no truth","1067 prior training only"],utc=utc()))
    meta=read(ISSUE)
    assert meta["lock"]==sha(LOCK)
    assert meta["code"]["stop_controls.py"]==sha(HOME/"stop_controls.py")
    if meta["code"]["issue_delta.py"]!=sha(Path(__file__)):
        assert meta["code"]["issue_delta.py"]==sha(OUT/"archive/issue_delta.py")
    if not CURRENT.exists():
        publish(CURRENT,dict(parent=sha(ISSUE),implementation=sha(Path(__file__)),utc=utc(),
           reason="Distinct target dates can share an archive watermark. Require strictly increasing target dates, "
                  "nondecreasing cutoffs, exact original input match and strictly prior documents."))
    audit=read(CURRENT)
    assert audit["parent"]==sha(ISSUE) and audit["implementation"]==sha(Path(__file__))
    return cfg


def verify_arrays(t,z,stage):
    pred=z["pred"]
    p=z["p"]
    n=len(z["ids"])
    k=len(SPEC[t]["classes"])
    assert tuple(z["arms"])==METHODS and tuple(z["seeds"])==SEEDS
    assert len(z["plans"])==len(set(z["plans"]))
    assert pred.shape==(len(METHODS),3,n) and p.shape==(*pred.shape,k)
    assert len(set(z["ids"]))==n and np.isin(pred,np.arange(k)).all()
    assert np.all(np.diff(z["times"])>=0)
    assert np.all(np.diff(z["dates"].astype("datetime64[D]").astype(int))>0)
    np.testing.assert_allclose(p.sum(-1),1.,atol=1.e-10,rtol=0)
    assert np.all(p>=0.) and np.isfinite(p).all()
    for key in ("ids","dates","times"):
        np.testing.assert_array_equal(z[key],matrix(stage,t,"background")[key])
    ctrl=matrix(stage,t,"controlled")
    data=matrix(stage,t,"impact")
    cols=z["columns"]
    assert cols.shape==(len(z["plans"]),3,n,2)
    assert np.all((cols>=-1)&(cols<ctrl["slots"].shape[1]))
    live=(cols>=0)
    assert not np.any(live[...,1]&~live[...,0])
    row=np.arange(n)[None,None,:,None]
    doc=ctrl["slots"][row,cols]
    assert np.all(doc[live]>=0)
    assert np.all((doc[...,0]!=doc[...,1])|~live[...,1])
    time=data["age"][row,cols][live]
    assert np.all((time>0)&(time<=336))
    pos=list(z["arms"])
    for name,num in zip(z["plans"],live,strict=True):
        v=p[pos.index(name)]
        no=~num.any(-1)
        # An empty read can still inherit previous hard decisions in the rolling versions.
        np.testing.assert_array_equal(v[no],p[pos.index("base")][no])
    pick=read(LOCK)["plans"][t]["last"]["selected"]
    for key in ("p","pred"):
        np.testing.assert_array_equal(z[key][pos.index("deployment")],z[key][pos.index(pick)])
    return n


def one(t,stage,cfg):
    begin=monotonic()
    path,done=checkpoint(stage,t,"predictions")
    if done:
        assert read(path.with_suffix(".json"))["manifest"]==sha(ISSUE)
        return
    plan=cfg["plans"][t]
    for d,script in (("background","background_bank.py"),("controlled","controlled_search.py"),
                     ("impact","impact.py")):
        evidence=read(OUT/stage/d/(t+".json"))
        assert evidence["code"]==cfg["code"][script]
    trial=Trial(t,stage,plan["prior"])
    assert min(trial.times)>plan["mature"]
    z=trial.fixed(plan["settings"])
    z=choose_credit.add(trial,z,plan["credit"])
    z=replace_second.add(trial,z)
    z=conditional_news.add(trial,z,plan["centered"])
    z=budgeted_search.add(trial,z,plan["last"])
    z=stop_controls.add(trial,z)
    n=verify_arrays(t,z,stage)
    refs={d:sha(OUT/stage/d/(t+".json")) for d in ("background","controlled","impact")}
    seal(path,stage,t,z,__file__,parents=refs,lock=sha(LOCK),manifest=sha(ISSUE),
         signature=digest(z["ids"].tolist()),selected=plan["last"]["selected"],seconds=monotonic()-begin)
    print(utc(),stage,t,"issued",n,len(z["arms"]),"arms",round(monotonic()-begin,2),flush=True)


def gather(stage):
    bank={}
    for t in TASKS:
        z=matrix(stage,t,"predictions")
        rec=read(OUT/stage/"predictions"/(t+".json"))
        assert rec["lock"]==sha(LOCK) and rec["manifest"]==sha(ISSUE)
        assert rec["code"] in (read(ISSUE)["code"]["issue_delta.py"],sha(Path(__file__)))
        for d,fp in rec["parents"].items():
            assert sha(OUT/stage/d/(t+".json"))==fp
        verify_arrays(t,z,stage)
        if stage=="cal":
            b=matrix("cal",t,"timecap")
            assert tuple(b["arms"])==COMPARATORS
            for key in ("ids","seeds"):
                np.testing.assert_array_equal(b[key],z[key])
            np.testing.assert_array_equal(b["p"].argmax(-1),b["pred"])
            np.testing.assert_allclose(b["p"].sum(-1),1.,atol=1.e-10,rtol=0)
            info=read(OUT/"cal/timecap"/(t+".json"))
            assert info["source"]==sha(OUT/"cal/encoder"/(t+".json"))
            assert info["code"]==sha(HOME/"timecap_votes.py")
            for key in ("arms","p","pred"):
                z[key]=np.concatenate([z[key],b[key]])
        bank[t]=z
    assert sum(len(z["ids"]) for z in bank.values())==COUNTS[stage]
    return bank


def frozen(stage):
    assert stage in STAGES
    return OUT/stage/"frozen.json"


def finalize(stage):
    cfg=manifest()
    bank=gather(stage)
    n=sum(len(z["ids"]) for z in bank.values())
    arms=next(iter(bank.values()))["arms"].tolist()
    assert all(z["arms"].tolist()==arms for z in bank.values())
    if stage=="paper":
        native_order(bank)
    folders=["predictions"]+(["timecap","encoder"] if stage=="cal" else [])
    files={str(f"{d}/{t}.json"):sha(OUT/stage/d/(t+".json")) for t in TASKS for d in folders}
    ids={t:digest(v["ids"].tolist()) for t,v in bank.items()}
    if not frozen(stage).exists():
        publish(frozen(stage),dict(stage=stage,n=n,methods=arms,lock=sha(LOCK),code=sha(CURRENT),
           ids=ids,order="verified native indices" if stage=="paper" else "same-origin comparator",
           files=files,target_labels_loaded=False,utc=utc()))
    d=read(frozen(stage))
    assert d["files"]==files and d["lock"]==sha(LOCK) and d["code"]==sha(CURRENT)
    assert d["ids"]==ids and d["n"]==n and d["methods"]==arms
    print(utc(),stage,n,len(arms),"verified frozen",sha(frozen(stage)),flush=True)
    return bank


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stages",choices=STAGES,nargs="+")
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    p.add_argument("--seal",action="store_true")
    args=p.parse_args()
    conf=manifest()
    for stage in args.stages:
        for t in args.tasks:
            one(t,stage,conf)
        if args.seal:
            finalize(stage)
