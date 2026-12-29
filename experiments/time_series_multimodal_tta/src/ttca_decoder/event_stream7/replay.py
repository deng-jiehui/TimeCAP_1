"""Training-only action replay. Only prior releases and resolved early practice outcomes."""
from stream_config import *
from stream_base import load,labels
from ask import folds,STATE
from act import cached
from embed import vec,formatted,auto,semantic,INDEX,state_query
from build_bank import candidates,NOTE
from reader import AXES,cache,apply
from collections import Counter,defaultdict
from scores import table
from functools import lru_cache
from check_base import vote

PLAY=OUT/"practice"
LOG=PLAY/"complete.json"
BUDGET=2
# The per-item exploratory readout is unscaled. No calibration scores or review labels enter this stage.
LOSS_CAP=np.log(3.)


def eligible(d,subset="events"):
    if subset=="all":return True
    if subset=="strict":return d["kind"] in {"incident","news","bulletin","calendar"}
    if subset=="scheduled":return d["kind"]=="scheduled"
    if subset=="measured":return d["kind"]!="scheduled" and bool(d["level"])
    if subset=="press":return d["kind"] in {"news","bulletin"}
    if subset=="revision":return d["kind"]=="revision"
    if subset=="events":return d["kind"]!="scheduled"
    raise KeyError(subset)


def act_class(z,i,value):
    return np.argmax(z["off"][:,i]+value*z["slope"][:,i],axis=-1)


def effect(z,i,shift,y):
    prior=z["p"][:,i]
    p=apply(prior,shift,1.,LOSS_CAP)
    truth=np.eye(p.shape[-1])[y]
    old=z["pred"][:,i]==y
    new=act_class(z,i,p)==y
    return dict(reward=float((np.sum((prior-truth)**2,axis=-1)-np.sum((p-truth)**2,axis=-1)).mean()/2),
             before=prior.mean(0).tolist(),after=p.mean(0).tolist(),corrected=int((~old&new).sum()),
             damaged=int((old&~new).sum()),changed=float(abs(p-prior).max()))


def learning(t):
    z=load(t)
    y=labels(t,"fit")
    cands=candidates(t)
    ix=np.flatnonzero(z["practice"])
    assert len(y)==parts(t)[0] and ix[-1]<len(y)
    assert z["end"][ix[-1]]<z["times"][rows(t,"cal")[0]]
    requests=[(int(i),d["uid"]) for i in ix for d in cands[i] if eligible(d)]
    saved=cache(t,"practice",requests)
    trace=[]
    q={x["i"]:x for x in cached("first","dev",t)}
    for i in ix:
        outcomes=[]
        for doc in cands[i]:
            if not eligible(doc):continue
            gain=effect(z,i,saved[int(i),doc["uid"]][AXES.index("conditional")],int(y[i]))
            outcomes.append(dict(uid=doc["uid"],source=doc["source"],kind=doc["kind"],**gain))
        trace.append(dict(i=int(i),id=str(z["ids"][i]),query=q[i]["query"],end=int(z["end"][i]),
                        truth=int(y[i]),outcomes=outcomes))
    return trace


def training_meta():
    return dict(index=sha(NOTE),vector=sha(INDEX/"initial_dev.json"),base=sha(SCREEN),
               code=sha(Path(__file__)),reader=sha(HERE/"reader.py"),practice=272,
               measure="per-outcome Brier decrease, no calibration or review data",budget=BUDGET)


def run():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    if LOG.exists():
        assert read(LOG)["inputs"]==training_meta()
        return
    start=monotonic()
    info=[]
    files={}
    for t in TASKS:
        f=PLAY/(t+".json")
        if not f.exists():
            current=monotonic()
            trace=learning(t)
            publish(f,dict(inputs=training_meta(),task=t,records=trace,seconds=monotonic()-current,utc=utc()))
        data=read(f)
        assert data["inputs"]==training_meta()
        files[t]=sha(f)
        records=data["records"]
        pool=defaultdict(list)
        for action in records:
            for d in action["outcomes"]:pool[d["source"]].append(d)
        print(utc(),t,len(records),sum(map(len,pool.values())),"counterfactual training reads",flush=True)
        for src,values in pool.items():
            info.append(dict(task=t,source=src,n=len(values),reward=np.mean([v["reward"] for v in values]),
                     corrected=sum(v["corrected"] for v in values),damaged=sum(v["damaged"] for v in values),
                     shifted=sum(v["changed"]>0 for v in values)))
    assert sum(len(read(PLAY/(t+".json"))["records"]) for t in TASKS)==272
    table(PLAY/"audit.csv",info)
    publish(LOG,dict(inputs=training_meta(),files=files,summary=sha(PLAY/"audit.csv"),seconds=monotonic()-start,utc=utc()))


@lru_cache(maxsize=None)
def memory(t):
    f=PLAY/(t+".json")
    assert read(LOG)["files"][t]==sha(f) and read(LOG)["inputs"]==training_meta()
    return read(f)["records"]


@lru_cache(maxsize=None)
def similarity(t):
    z=load(t)
    # Similar cases are based solely on the pre-search summary, uncertainty and disagreement.
    records=read(STATE/(t+".json"))["states"]
    keys=sorted(map(int,records))
    vecs=np.stack([vec(formatted(auto(t,z,i))) for i in keys])
    numerics=np.stack([np.vstack([np.array(records[str(i)]["prior"]),z["p"][:,i].mean(0)]) for i in keys])
    text=1.-vecs@vecs.T
    dif=np.sqrt(((numerics[:,None]-numerics[None,:])**2).mean((2,3)))
    past=np.flatnonzero(z["practice"][keys])
    dist=text/max(1.e-6,np.median(text[np.ix_(past,past)]))+dif/max(1.e-6,np.median(dif[np.ix_(past,past)]))
    return {i:j for j,i in enumerate(keys)},dist


def neighbors(t,z,i):
    positions,dist=similarity(t)
    available=[(float(dist[positions[i],positions[row["i"]]]),row) for row in memory(t) if row["end"]<z["times"][i]]
    return sorted(available,key=lambda x:(x[0],x[1]["i"]))


if __name__=="__main__":run()
