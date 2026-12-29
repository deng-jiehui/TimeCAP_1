"""Dated inputs, experiment contract and receipts for the seven original tasks."""
from pathlib import Path
import csv
from time import monotonic
import numpy as np
from study_config import (RUN as HISTORY, ROOT, SPEC, SEEDS, SEED, PRE, FITS, SOURCE,
                          WINDOWS, sha, read, publish, digest, save_npz, utc, load_config)
from check_base import receipt
from trajectories import load

HOME=Path(__file__).resolve().parent
OUT=ROOT/"timecap_event_delta7_qwen35_9b_h64_b2_tok48_s2022-26"
STAGES=("policy","cal","paper")
COUNTS={"policy":1281,"cal":1067,"paper":1782}
OLD=HISTORY/"lock.json"
PLAN=OUT/"setup.json"
LOCK=OUT/"lock.json"
TASKS=tuple(SPEC)


def split(t):
    # A nested chronological 60/20/20 split within the original fit prefix.
    n=int(PRE[t]["fit"])
    a=FITS[t]["policy_start"]
    b=4*n//5
    assert a==3*n//5 and a<b-1<n
    return a,b,n


def time_indices(t,part):
    a,b,n=split(t)
    return {"learn":np.arange(0,b-a-1),"gap":np.array([b-a-1]),
            "check":np.arange(b-a,n-a),"all":np.arange(n-a)}[part]


def base_receipt(stage,t,folder):
    return HISTORY/stage/folder/(t+".json")


def old(stage,t,folder="paths"):
    assert stage in STAGES
    path=base_receipt(stage,t,folder)
    assert sha(path)==read(PLAN)["parents"][str(path.relative_to(HISTORY))]
    return load(stage,t,folder)


def matrix(stage,t,folder):
    path=OUT/stage/folder/(t+".npz")
    info=read(path.with_suffix(".json"))
    assert info["stage"]==stage and info["task"]==t and info["data"]==sha(path)
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def checkpoint(stage,t,folder):
    path=OUT/stage/folder/(t+".npz")
    rec=path.with_suffix(".json")
    if rec.exists():
        matrix(stage,t,folder)
        return path,True
    return path,False


def seal(path,stage,t,arrays,code,**other):
    assert path.name==t+".npz"
    fp=save_npz(path,**arrays)
    return publish(path.with_suffix(".json"),dict(task=t,stage=stage,n=len(arrays["ids"]),data=fp,
                         code=sha(Path(code)),utc=utc(),**other))


def setup():
    if PLAN.exists():
        check()
        return
    ts=monotonic()
    cfg=load_config()
    known=read(HISTORY/"screen.json")
    assert known["table"]==sha(HISTORY/"screen.csv")
    f=list(csv.DictReader((HISTORY/"screen.csv").open(encoding="utf-8-sig")))
    screen={v["task"]:v for v in f if v["arm"]=="semantic"}
    usable=[t for t in known["eligible"] if screen[t]["role"]=="informative"]
    assert len(screen)==7 and len(usable)>0
    stages={}
    names=["screen.csv","screen.json","index/complete.json","features/complete.json","discovery.json",
           "cal/background/complete.json","paper/background/complete.json","lock.json","supplement/design.json"]
    for stage in STAGES:
        if stage!="policy":
            names.extend([stage+"/predictions/frozen.json","supplement/"+stage+"/frozen.json"])
        stages[stage]={}
        for t in TASKS:
            folders=["paths","states","branches","ask"]
            if stage!="policy":
                folders+=["background","predictions"]
            names.extend(f"{stage}/{f}/{t}.json" for f in folders)
            with receipt(stage,t) as z:
                assert len(set(z["ids"]))==len(z["ids"])
                stages[stage][t]=dict(n=len(z["ids"]),first=int(z["times"][0]),last=int(z["times"][-1]),
                            order=digest(z["ids"].tolist()))
                if stage=="policy":
                    ids=time_indices(t,"check")
                    tr=time_indices(t,"learn")
                    assert len(time_indices(t,"all"))==len(z["ids"])
                    assert int(max(z["reveal"][tr]))<int(z["times"][ids[0]])
                    stages[stage][t].update(fit=len(tr),check=len(ids),mature=int(max(z["reveal"])))
        assert sum(z["n"] for z in stages[stage].values())==COUNTS[stage]
    parents={k:sha(HISTORY/k) for k in names}
    design=dict(goals=["increase time-ordered calibration score against frozen semantic background",
        "attribute event retrieval vs auto, equal amount, no event, second-body mask"],
        review="historical calibration only, no select or endpoint scoring",
        fixed_fields="frozen first two 9B recommendations",search="two archive reads, free follow-up",
        source=cfg["revision"],seeds=SEEDS,generation=SEED,temperature=0,top_p=1.,max_tokens=48,
        repeated_generation=False,screen=screen,eligible=usable,stages=stages,parents=parents,
        blocks=[8,4,16],bootstrap=20000,horizon=64,seconds=monotonic()-ts,utc=utc(),code=sha(Path(__file__)))
    for t in TASKS:
        x=screen[t]
        print(t,x["kappa"],x["balanced_accuracy"],x["permutation_p"],t in usable,stages["policy"][t]["check"])
    publish(PLAN,design)


def check():
    cfg=read(PLAN)
    assert cfg["code"]==sha(Path(__file__)) and all(sha(HISTORY/f)==fp for f,fp in cfg["parents"].items())
    return cfg


if __name__=="__main__":
    setup()
