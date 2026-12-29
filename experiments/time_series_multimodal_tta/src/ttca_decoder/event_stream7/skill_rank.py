"""Strong non-generative controls trained on past counterfactual prediction errors."""
from stream_config import *
from stream_base import load,labels
from expanded import record,retrieved,ranked
from replay import LOSS_CAP,neighbors
from reader import apply
from search import query_for
from analogs import guarded,MODES
from collections import defaultdict
from functools import lru_cache

LEARN=OUT/"past_value"


@lru_cache(maxsize=None)
def signals(t,scope):
    z=load(t)
    y=labels(t,"fit")
    ix=np.flatnonzero(z["practice"])
    requests=[(int(i),d["uid"]) for i in ix for d in retrieved(t,int(i),scope)]
    scores=guarded(t,"practice",requests,scope!="previous")
    outcome={}
    for i in ix:
        assert z["end"][i]<z["times"][rows(t,"cal")[0]]
        p=z["p"][:,i]
        truth=np.eye(p.shape[-1])[y[i]]
        baseline=((p-truth)**2).sum(-1).mean()/2
        record_rows=[]
        for d in retrieved(t,int(i),scope):
            lr=scores[int(i),d["uid"]]
            per_level={}
            for key in ("joint","level"):
                new=apply(p,lr[MODES.index(key)],.5,LOSS_CAP)
                per_level[key]=float(baseline-((new-truth)**2).sum(-1).mean()/2)
            record_rows.append(dict(uid=d["uid"],source=d["source"],values=per_level))
        outcome[int(i)]=record_rows
    return outcome


def export(t,scope):
    f=LEARN/scope/(t+".json")
    if not f.exists():
        start=monotonic()
        rows=signals(t,scope)
        publish(f,dict(source=sha(Path(__file__)),cohort=sha(SCREEN),rows=rows,
                    count=sum(len(q) for q in rows.values()),utc=utc(),seconds=monotonic()-start))
    d=read(f)
    assert d["source"]==sha(Path(__file__)) and d["cohort"]==sha(SCREEN)
    return d


@lru_cache(maxsize=30)
def credits(t,scope):
    return {int(i):v for i,v in export(t,scope)["rows"].items()}


@lru_cache(maxsize=4000)
def expected(t,i,scope,how):
    pool=credits(t,scope)
    z=load_ref(t)
    rows=neighbors(t,z,i)
    results=defaultdict(list)
    for distance,past in rows:
        j=past["i"]
        assert z["end"][j]<z["times"][i]
        collect=defaultdict(list)
        for d in pool[j]:collect[d["source"]].append(d["values"][how])
        for s,v in collect.items():results[s].append((distance,np.mean(v)))
    score={}
    for s,v in results.items():
        d,r=np.array(v).T
        w=1/(1.+d)
        score[s]=float(w@r/(1.+w.sum()))
    return score


@lru_cache(maxsize=7)
def load_ref(t):
    return load(t)


def predict(t,i,split,scope,how,method="value"):
    q=query_for(t,i,"auto",split)
    options=ranked(t,i,q,scope)
    if not options:return ()
    gain=expected(t,i,scope,how)
    top=max(options,key=lambda uid:gain.get(record(uid)["source"],0.))
    if method=="skip" and gain.get(record(top)["source"],0.)<=0:return ()
    return top,


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("scope",choices=("previous","fresh"))
    phase=p.parse_args().scope
    for task in TASKS:
        print(utc(),task,export(task,phase)["count"],flush=True)
