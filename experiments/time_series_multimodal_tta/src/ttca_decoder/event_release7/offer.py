"""Open proposals and non-generative controls. Only prior outcomes may choose between current documents."""
from release_effect import *
from requests9 import question,verify_queries
from stream_base import labels
from release_index import options,page
from embed import state_query
from unittest.mock import patch
from search import query_for
import expanded,search
from argparse import ArgumentParser

AUTOMATIC=("auto","topic","plain","experienced","credit","advantage","relevance")
PROPOSALS=("agent",*AUTOMATIC)
PRACTICE=RUN/"learning"


@lru_cache(maxsize=30000)
def rank(t,i,request,extended,method="hybrid"):
    if not request:return ()
    def available(t,i,unused):return options(t,i,extended)
    with patch.multiple(expanded,record=page,data=state,retrieved=available):
        return expanded.ranked(t,i,request,"augmented" if extended else "core",method)


def by_source(hit):
    return page(hit[0])["source"] if hit[0] else ""


def by_kind(hit):
    return page(hit[0])["kind"] if hit[0] else ""


def q_base(t,i):
    return auto(t,state(t),i)


@lru_cache(maxsize=15000)
def earlier_trust(t,i):
    # The automatic ranker that won the earlier calibration. Only resolved training records.
    benefits=defaultdict(list)
    for dist,r in neighbors_by_id(t,i):
        source=defaultdict(list)
        for item in r["outcomes"]:source[item["source"]].append(item["reward"])
        for k,rows in source.items():benefits[k].append((1./(1.+dist),np.mean(rows)))
    ret={}
    for k,raw in benefits.items():
        w,score=np.array(raw).T
        ret[k]=float(w@score/np.sqrt(1.e-12+(w*w)@(score*score)+np.mean(score*score)))
    return ret


def predecessor(t,i,casebook):
    for distance,example in neighbors_by_id(t,i):
        row=casebook[example["i"]]
        assert row["end"]<int(state(t)["times"][i])
        yield 1./(1.+distance),row


def held_credit(t,i,book):
    impact=defaultdict(float)
    weight=defaultdict(float)
    for w,r in predecessor(t,i,book):
        for src,gain in r["credit"].items():
            impact[src]+=w*gain
            weight[src]+=w
    return {k:v/(1.+weight[k]) for k,v in impact.items()}


def offers(t,i,phase,extended,book):
    a=q_base(t,i)
    b=SPEC[t]["question"]
    free=question(t,i,phase)
    hits=rank(t,i,a,extended)
    def top(opts,q):
        return (opts[0],q) if opts else ("","")
    source=earlier_trust(t,i)
    gain=held_credit(t,i,book)
    def priority(table):
        return sorted(hits,key=lambda k:-table.get(page(k)["source"],0.))
    # Historical support for candidate utility, with the ordinary ordering breaking ties.
    # Give an automatic method access to the full catalogue, not just to two proposals.
    sequence=priority(gain)
    coverage=rank(t,i,b,extended)
    joined=sorted(hits,key=lambda k:hits.index(k)+coverage.index(k))
    allowed=set(hits[:1]+coverage[:1])
    return dict(auto=top(hits,a),topic=top(coverage,b),plain=top(rank(t,i,a,extended,"plain"),a),
        experienced=top(priority(source),a),credit=top(sequence,a),
        advantage=top([uid for uid in sequence if uid in allowed],a),relevance=top(joined,a),
        agent=top(rank(t,i,free,extended),free))


def save_training(t):
    f=PRACTICE/(t+".json")
    if f.exists():return
    start=monotonic()
    verify_queries(t,"practice")
    z=state(t)
    y=labels(t,"fit")
    book={}
    for j in locations(t,"practice"):
        i=int(j)
        p=z["p"][:,i]
        assert z["end"][i]<z["times"][locations(t,"cal")[0]]
        truth=np.eye(p.shape[-1])[y[i]]
        def loss(x):
            return float(((x-truth)**2).sum(-1).mean()/2)
        before=loss(p)
        def reward(uid,q):
            return before-loss(prediction(t,"practice",i,uid,q))
        shared=q_base(t,i)
        candidates=options(t,i)
        queries=offers(t,i,"practice",True,book)
        credits=defaultdict(list)
        for d in candidates:
            credits[d["source"]].append(reward(d["uid"],shared))
        observed={}
        for name,(key,q) in queries.items():
            observed[name]=dict(uid=key,source=by_source((key,q)),kind=by_kind((key,q)),gain=reward(key,q))
        book[i]=dict(end=int(z["end"][i]),i=i,n=len(candidates),offers=observed,
                     credit={k:float(np.mean(g)) for k,g in credits.items()})
    publish(f,dict(code=sha(Path(__file__)),catalogue=sha(CATALOGUE),reader=sha(CODE/"release_effect.py"),
               credit=sha(MEASURED/"practice"/(t+".json")),seconds=monotonic()-start,utc=utc(),book=list(book.values())))
    print(utc(),t,len(book),sum(r["n"] for r in book.values()),flush=True)


@lru_cache(maxsize=7)
def training(t):
    v=read(PRACTICE/(t+".json"))
    assert v["code"]==sha(Path(__file__)) and v["catalogue"]==sha(CATALOGUE)
    return {r["i"]:r for r in v["book"]}


if __name__=="__main__":
    activate()
    assert not FROZEN.exists()
    for t in TASKS:save_training(t)
