"""Use the final reader on a resolved practice prefix. The labels are confined to that prefix."""
from stream_config import *
from skill_rank import credits,LEARN
from search import query_for
from expanded import record,verify
from replay import memory,LOSS_CAP,LOG
from body_evidence import narrative,observe
from passages import MANIFEST,readable,checked
from reader import apply
from stream_base import load,labels
from functools import lru_cache

PAST=OUT/"practice"/"combined"
SCALE=.5


def training(t):
    items=credits(t,"fresh")
    z=load(t)
    y=labels(t,"fit")
    assert [r["i"] for r in memory(t)]==list(items.keys())
    first=rows(t,"cal")[0]
    samples=[]
    for i,docs in items.items():
        assert z["practice"][i] and z["end"][i]<z["times"][first]
        q=query_for(t,i,"first","dev") or SPEC[t]["question"]
        base=z["p"][:,i]
        truth=np.eye(base.shape[-1])[y[i]]
        by_page=[]
        for d in docs:
            item=record(d["uid"])
            gain=d["values"]["level"]
            if readable(item):
                shift,_,n=observe(t,"practice",i,d["uid"],q,"body")
                new=apply(base,shift,SCALE,LOSS_CAP)
                gain=float(((base-truth)**2-(new-truth)**2).sum(-1).mean()/2)
            by_page.append(dict(uid=d["uid"],gain=gain))
        samples.append(dict(i=i,state=int(base.mean(0).argmax()),label=int(y[i]),
                            query=q,pages=by_page))
    return samples


def signature(t):
    return dict(code=sha(Path(__file__)),reader=sha(HERE/"body_evidence.py"),bank=verify(),
         passages=sha(MANIFEST),scale=SCALE,practice=sha(LOG),replay=sha(LEARN/"fresh"/(t+".json")))


@lru_cache(maxsize=7)
def prior(t):
    f=PAST/(t+".json")
    entry=read(f)
    assert entry["signature"]==signature(t)
    return entry["rows"]


if __name__=="__main__":
    assert not LOCK.exists()
    checked()
    for t in TASKS:
        start=monotonic()
        dest=PAST/(t+".json")
        if not dest.exists():
            data=training(t)
            publish(dest,dict(signature=signature(t),rows=data,utc=utc(),seconds=monotonic()-start))
        pages=[d for x in prior(t) for d in x["pages"]]
        print(utc(),t,len(prior(t)),len(pages),sum(bool(d["gain"]) for d in pages),flush=True)
