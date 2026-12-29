"""A paired, single-open search comparison. Shared classifier and conditional historical evidence."""
from stream_config import *
from stream_base import labels,load
from expanded import ranked,record,additional,combined,data,eligible,external
from search import query_for
from reader import apply
from replay import LOSS_CAP
from analogs import MODES,guarded
from calibrate import CAL,line,aggregate
from ask import folds
from scores import table
from collections import defaultdict,Counter
from functools import lru_cache
from argparse import ArgumentParser

ACTIONS=("auto","plain","experience","question","learned_auto","first","adapt","counter",
        "counter_plain","counter_experience","delayed","auto2","counter2")
# Read 1 single different record for each one-read rule; never combine their predictions.
BASIC=("auto","plain","experience","question","learned_auto")
AGENT=("first","adapt","counter","counter_plain","counter_experience")
READS=("level","joint")
SCALES=(.25,.5,1.)
PENALTY=(0.,.5,1.)


def phase_rows(t,phase):
    assert phase in ("cal","review")
    return rows(t,phase)


def history_length(t,phase):
    return next(m for tag,m,_ in folds(t) if tag==phase)


def classify(z,p,ix,freq,decision):
    if decision=="balanced":
        return (z["off"][:,ix]+z["slope"][:,ix]*p).argmax(-1)
    if decision=="mode":return p.argmax(-1)
    return (p/freq**float(decision)).argmax(-1)


def prior(t,phase):
    m=history_length(t,phase)
    k=len(SPEC[t]["classes"])
    y=labels(t,"fit")
    if phase=="review":
        assert LOCK.exists()
        from stream_base import support
        y=support(t)[0].y[:m]
    assert len(y)==m
    return (np.bincount(y,minlength=k)+1)/(m+k)


def from_earlier(t,i,split):
    keys=rows(t,"cal" if split=="dev" else "review")
    z=data(t)
    previous=[j for j in keys if j<i and z["times"][j]<z["times"][i]]
    if previous:return query_for(t,int(previous[-1]),"counter",split)
    if split=="review":
        return query_for(t,int(rows(t,"cal")[-1]),"counter","dev")
    return SPEC[t]["question"]


def choose(t,i,split,name,scope):
    if name=="regular":return ()
    if name=="delayed":q=from_earlier(t,i,split)
    else:
        approach={"first":"first","adapt":"adapt","question":"question"}
        agent="counter" if name.startswith("counter") else approach.get(name,"auto")
        q=query_for(t,i,agent,split)
    method="plain" if "plain" in name else "learned" if "experience" in name else "hybrid"
    hits=ranked(t,i,q,scope,method)
    if name=="learned_auto":
        # Deterministic high-credit source baseline: no LLM-generated request or current value.
        from search import trust
        benefit=trust(t,i)
        hits=tuple(sorted(hits,key=lambda k:-benefit.get(record(k)["source"],0.)))
    if name in ("auto2","counter2") and hits:
        return hits[:1]+ranked(t,i,q,scope,method,hits[0])[:1]
    return hits[:1]


def book(t,phase,scope,methods=ACTIONS):
    if phase=="review":assert LOCK.exists() and not SCORE.exists()
    s="dev" if phase=="cal" else "review"
    return {int(i):{name:choose(t,int(i),s,name,scope) for name in methods} for i in rows(t,phase)}


def outcomes(t,phase,plans,ext):
    assert list(plans)==rows(t,phase).tolist()
    requests={(i,uid) for i,arms in plans.items() for docids in arms.values() for uid in docids}
    return guarded(t,phase,requests,ext=ext)


def change(base,plans,scores,key,axis):
    z=np.zeros_like(base)
    pos=MODES.index(axis)
    for j,(i,row) in enumerate(plans.items()):
        for uid in row[key]:
            z[:,j]+=scores[i,uid][pos]
    return z


def development(t,scope,log,origins):
    assert t in qualified()
    z=data(t)
    ix=rows(t,"cal")
    freq=prior(t,"cal")
    y=labels(t,"cal")
    base=z["p"][:,ix]
    plans=book(t,"cal",scope)
    score=outcomes(t,"cal",plans,scope!="previous")
    for name in ("regular",*ACTIONS):
        if name!="regular":
            heads=[arms[name] for arms in plans.values()]
            origins.append(dict(task=t,method=name,scope=scope,n=len(ix),reads=sum(map(len,heads)),
                missing=sum(not a for a in heads),different=sum(a[:1]!=d["auto"][:1] for a,d in zip(heads,plans.values())),
                sources=dict(Counter(record(uid)["source"] for ids in heads for uid in ids))))
        for mode in READS if name!="regular" else ("none",):
            delta=change(base,plans,score,name,mode) if name!="regular" else np.zeros_like(base)
            for beta in SCALES if name!="regular" else (0.,):
                p=apply(base,delta,beta,LOSS_CAP)
                for balance in PENALTY:
                    pred=classify(z,p,ix,freq,balance)
                    ref=classify(z,base,ix,freq,balance)
                    config=f"{mode}/{beta:g}/{balance:g}"
                    log.append(line(t,name,config,y,p,pred,ref))
    print(utc(),t,len(score),"unique queries compared",flush=True)


def run(scope):
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    path=CAL/("one_"+scope)
    if (path/"complete.json").exists():return
    assert not LOCK.exists() and not SEAL.exists()
    start=monotonic()
    record_set=[]
    usage=[]
    for t in qualified():development(t,scope,record_set,usage)
    overall=aggregate(record_set)
    table(path/"mean.csv",overall)
    table(path/"per_task.csv",record_set)
    table(path/"routes.csv",usage)
    publish(path/"complete.json",dict(tasks=qualified(),code=sha(Path(__file__)),scope=scope,
            parameters=[PENALTY,READS,SCALES],utc=utc(),seconds=monotonic()-start,
            tables={p.name:sha(p) for p in path.glob("*.csv")},review=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("scope",choices=("previous","fresh"))
    run(p.parse_args().scope)
