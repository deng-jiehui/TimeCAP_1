"""Comparative development diagnostics. Only informative calibration rows can choose a variant."""
from stream_config import *
from stream_base import labels
from strategy import Study,simple,learned,second
from check_base import stats,vote
from scores import table
from argparse import ArgumentParser
from collections import Counter,defaultdict
from reader import AXES
from functools import lru_cache
from replay import LOG

CAL=OUT/"calibration"
BINARY=("macro_f1","kappa","balanced_accuracy","accuracy","auroc","brier")


def vector(y,p,pred):
    k=p.shape[-1]
    assert p.shape==(len(SEEDS),len(y),k)
    loss=((p-np.eye(k)[y])**2).sum(-1).mean(-1)/2
    return np.column_stack([stats(y,pred,p),loss])


def line(t,name,mode,y,p,pred,ref):
    stats3=vector(y,p,pred)
    old=ref==y
    new=pred==y
    values={k:float(v) for k,v in zip(BINARY,stats3.mean(0),strict=True)}
    return dict(task=t,method=name,mode=mode,**values,
            corrected=int((~old&new).sum()),damaged=int((old&~new).sum()),
            flipped=int((pred!=ref).sum()),sd=float(stats3[:,0].std(ddof=1)))


def inspect(study,log,usage):
    t=study.t
    assert t in qualified() and study.phase=="cal"
    y=labels(t,"cal")
    for key in study.keys:
        used=Counter(study.kind[uid] for r in study.plan.values() for uid in r[key])
        usage.append(dict(task=t,method=key,n=len(y),reads=sum(used.values()),usage=dict(used)))
        for mode in AXES:
            p,a=study.predict(key,mode)
            log.append(line(t,key,mode,y,p,a,study.ref))


def aggregate(log):
    result=[]
    groups=defaultdict(list)
    for r in log:groups[r["method"],r["mode"]].append(r)
    for (name,mode),items in groups.items():
        assert {r["task"] for r in items}==set(qualified())
        measures={k:np.mean([r[k] for r in items]) for k in BINARY}
        result.append(dict(method=name,mode=mode,**measures,
                      corrected=sum(r["corrected"] for r in items),damaged=sum(r["damaged"] for r in items)))
    return result


def run(name,stages):
    assert not LOCK.exists() and not SEAL.exists()
    folder=CAL/name
    if (folder/"complete.json").exists():return
    start=monotonic()
    log,usage=[],[]
    for t in qualified():
        st=Study(t,"dev",stages)
        inspect(st,log,usage)
        print(utc(),t,len(st.scores),flush=True)
    summary=aggregate(log)
    table(folder/"per_task.csv",log)
    table(folder/"mean.csv",summary)
    table(folder/"use.csv",usage)
    publish(folder/"complete.json",dict(training=sha(LOG),inputs={mod:sha(HERE/(mod+".py"))
             for mod in ("calibrate","search","reader","strategy")},tasks=qualified(),
             utc=utc(),seconds=monotonic()-start,review=False,
             results={f.name:sha(f) for f in folder.glob("*.csv")}))
    for row in summary:
        if row["mode"]=="conditional":
            print(row["method"],round(row["macro_f1"]*100,3),round(row["auroc"]*100,3),
                  row["corrected"],row["damaged"],flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("round",choices=("opening","adapt","rewrite"))
    phase=p.parse_args().round
    run(phase,{"opening":[simple],"adapt":[learned],"rewrite":[second]}[phase])
