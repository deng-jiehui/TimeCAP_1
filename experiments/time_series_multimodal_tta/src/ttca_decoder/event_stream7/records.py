"""One dated evidence contract. Source adapters decode publications; they never forecast."""
from stream_config import *
from datetime import datetime,timezone
from collections import defaultdict
from hashlib import sha256
from functools import lru_cache
from registry import CITY
from opening import stamp
import re,json

PLACES=dict(zip(TASKS,CITY,strict=True))
CLOCK=3600
POOLS=ARCHIVE/"banks"
NOTE=BANK/"complete.json"
ORIGIN=OUT/"origin"


def surface(x):
    return re.sub(r"\s+"," ",str(x)).strip()


def dated(raw):
    return int(datetime.fromisoformat(raw).replace(tzinfo=timezone.utc).timestamp())


def values(arr):
    return [float(x) if np.isfinite(x) else None for x in np.asarray(arr,float).ravel()]


def card(source,kind,ts,link,title,body,display,fields=(),change=(),*,begin=None,until=None,scope="",evidence=()):
    assert ts>0 and link and body.strip() and display.strip()
    item=dict(source=source,kind=kind,ts=int(ts),url=link,headline=surface(title),scope=scope,
            begin=int(begin) if begin is not None else None,until=int(until) if until is not None else None,
            body=body.strip(),display=surface(display),level=values(fields),change=values(change),
            evidence=list(evidence))
    item["content"]=sha256(item["body"].encode()).hexdigest()
    item["uid"]=digest(item)[:26]
    return item


def valid(item,subject,ts,end):
    if not ts or item["ts"]>ts or end<=ts:return False
    if item["scope"] and item["scope"]!=subject:return False
    if item["begin"] is not None and end<=item["begin"]:return False
    if item["until"] is not None and item["until"]<=ts:return False
    return True


def check(items,t,z):
    assert len(items)==len(z["ids"])
    for i,docs in enumerate(items):
        assert len(set(d["uid"] for d in docs))==len(docs)
        for d in docs:
            assert valid(d,PLACES[t],int(z["times"][i]),int(z["end"][i])),(d["headline"],t,i)
            assert all(np.isfinite(v) for field in ("level","change") for v in d[field] if v is not None)
        assert len(set(d["source"] for d in docs if d["level"]))==sum(bool(d["level"]) for d in docs)


def fmt(x,n=2):
    return f"{x:.{n}f}" if np.isfinite(x) else "unknown"


def readouts(names,now,old=None,n=2):
    a=[]
    for i,(name,v) in enumerate(zip(names,now,strict=True)):
        if not np.isfinite(v):continue
        prior=f"{fmt(old[i],n)} to " if old is not None and np.isfinite(old[i]) else ""
        a.append(f"{name} {prior}{fmt(v,n)}")
    return ", ".join(a)


def scaled_summary(a):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.concatenate([f(a,axis=0) for f in (np.nanmean,np.nanmax,np.nanmin)])
