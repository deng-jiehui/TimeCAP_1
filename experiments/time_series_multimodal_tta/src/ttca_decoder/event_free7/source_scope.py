"""Prospective archive eligibility fix. No outcomes, review routes, new model calls or rescoring."""
from collections import Counter
from pathlib import Path
from time import monotonic
import os
import re
from origin7_zones import PILS
from free_config import HERE,INDEX,OUT,TASKS,read,sha,publish
from make_index import load_pool
from baseline import load
from archive_search import Catalog

REGIONAL={"discussion":"", "NOW":"NOW", "HWO":"HWO", "LSR":"LSR"}
DEST=OUT/"prospective"
NOTE=DEST/"calibration_scope.json"


def scope(document):
    # Publisher-format adapter. Only products with a machine-readable issuing office are tagged.
    if document["stream"] not in REGIONAL:
        return None
    prefix=REGIONAL[document["stream"]]
    m=re.fullmatch(prefix+r"([A-Z0-9]{3})",document["issuer"])
    return frozenset(("NWS/"+m[1],)) if m else frozenset()


def locations(t):
    code=PILS.get(t,("",))[0]
    return frozenset(("NWS/"+code[-3:],)) if code else frozenset()


def allowed(request,coverage):
    if coverage is None:
        return True
    return bool(request & coverage)


def constrain(docs,views,targets):
    # This is a further restriction of an existing time/validity mask, never an expansion.
    areas=[scope(doc) for doc in docs]
    new={}
    for uid,request in targets.items():
        view=views[uid]
        ids=[i for i in view["eligible"] if allowed(request,areas[i])]
        new[uid]=dict(view,eligible=ids)
    return new


def scoped_catalog(docs,views,similarity,targets):
    """Apply before ranking to every route of a NEW run, including the automatic comparator."""
    assert views.keys()==targets.keys()
    return Catalog(docs,constrain(docs,views,targets),similarity)


def preflight():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    x=frozenset(("NWS/AAA",))
    y=frozenset(("NWS/BBB",))
    assert not allowed(x,y) and allowed(x,x) and allowed(x,None)
    assert not allowed(frozenset(),x) and not allowed(x,frozenset())
    sample=[dict(stream="discussion",issuer="AAA"),dict(stream="NOW",issuer="NOWBBB"),
            dict(stream="news",issuer="GLOBAL"),dict(stream="HWO",issuer="HWOAAA")]
    v={s:dict(eligible=[0,1,2]) for s in ("a","b","c")}
    sample_windows=constrain(sample,v,dict(a=x,b=y,c=frozenset()))
    assert [w["eligible"] for w in sample_windows.values()]==[[0,2],[1,2],[2]]
    assert all(3 not in w["eligible"] for w in sample_windows.values())
    docs,views=load_pool()
    totals=Counter()
    counts={}
    for t in TASKS:
        z=load(t)
        ids=z["ids"][z["phase"]=="cal"].tolist()
        restricted=constrain(docs,views,{uid:locations(t) for uid in ids})
        c=Counter(origins=len(ids),before=0,after=0,missing=0,wrong=0)
        for uid,v in restricted.items():
            before,after=views[uid]["eligible"],v["eligible"]
            assert set(after)<=set(before)
            c["before"]+=len(before)
            c["after"]+=len(after)
            c["missing"]+=int(len(after)<2)
            c["wrong"]+=sum(not allowed(locations(t),scope(docs[i])) for i in after)
        counts[t]=dict(c)
        totals.update(c)
    assert totals["origins"]==375 and totals["wrong"]==0
    result=dict(source=sha(INDEX),code=sha(Path(__file__)),tasks=counts,totals=dict(totals),
                forecast=False,outcomes=False,review=False,
                scope="Future use only. Office identifiers cannot establish city-level or temporal support.")
    publish(NOTE,result)
    print(totals)


if __name__=="__main__":
    preflight()
