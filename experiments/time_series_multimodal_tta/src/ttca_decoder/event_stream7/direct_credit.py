"""Matched non-LLM alternative. Same experiential credits, archived pool, prompt budget and fixed reader."""
from stream_config import *
from experience import prior
from expanded import record,ranked
from replay import neighbors
from search import data,query_for
from collections import defaultdict
from functools import lru_cache


@lru_cache(maxsize=7)
def history(t):
    return {r["i"]:r for r in prior(t)}


@lru_cache(maxsize=4000)
def prefer(t,i,split):
    q=query_for(t,i,"auto",split)
    ids=ranked(t,i,q)
    if not ids:return ()
    panel=history(t)
    total=defaultdict(float)
    weight=defaultdict(float)
    z=data(t)
    for dist,row in neighbors(t,z,i):
        assert row["end"]<z["times"][i]
        seen=defaultdict(list)
        for page in panel[row["i"]]["pages"]:
            seen[record(page["uid"])["source"]].append(page["gain"])
        for key,x in seen.items():
            total[key]+=float(np.mean(x))/(1.+dist)
            weight[key]+=1./(1.+dist)
    benefit={k:v/(weight[k]+1.) for k,v in total.items()}
    return max(ids,key=lambda k:benefit.get(record(k)["source"],0.)),
