"""Matched event search policies and evaluation on the same fixed reference."""
from stream_config import *
from stream_base import load
from replay import BUDGET,eligible
from reader import cache,AXES,apply
from search import route,query_for,text,match,data,trust
from build_bank import candidates
from functools import lru_cache
from scipy.special import softmax
from collections import Counter

BASELINE="regular"


def simple(t,i,split):
    return {"regular":(),
            "auto":route(t,i,split),
            "auto_learned":route(t,i,split,rank="experience"),
            "auto_question":route(t,i,split,"question"),
            "unguided":route(t,i,split,"first"),
            "unguided_learned":route(t,i,split,"first",rank="experience"),
            "auto_scheduled":route(t,i,split,subset="scheduled"),
            "auto_strict":route(t,i,split,subset="strict"),
            "auto_news":route(t,i,split,subset="press"),
            "auto_all":route(t,i,split,subset="all"),
            "auto_revisions":route(t,i,split,subset="revision")}


def learned(t,i,split):
    return dict(adapt=route(t,i,split,"adapt"),
             adapt_learned=route(t,i,split,"adapt",rank="experience"),
             adapt_one=route(t,i,split,"adapt",budget=1),
             adapt_strict=route(t,i,split,"adapt",subset="strict"),
             adapt_news=route(t,i,split,"adapt",subset="press"),
             adapt_all=route(t,i,split,"adapt",subset="all"),
             adapt_scheduled=route(t,i,split,"adapt",subset="scheduled"))


def second(t,i,split):
    actual=route(t,i,split,"adapt",follow="follow")
    return dict(rewrite=actual,
             auto_same=route(t,i,split,budget=len(actual)),
             learned_same=route(t,i,split,rank="experience",budget=len(actual)))


def plan_for(t,split,stages):
    assert split in ("dev","review")
    if split=="review":assert LOCK.exists()
    phase="cal" if split=="dev" else "review"
    all_docs=candidates(t)
    results={}
    for ix in rows(t,phase):
        i=int(ix)
        docids={v["uid"] for v in all_docs[i]}
        arms={}
        for stage in stages:
            a=stage(t,i,split)
            assert arms.keys().isdisjoint(a.keys())
            arms.update(a)
        assert all(len(s)==len(set(s))<=BUDGET and set(s)<=docids for s in arms.values())
        if results:assert arms.keys()==results[next(iter(results))].keys()
        results[i]=arms
    return results


class Study:
    def __init__(self,t,split,stages):
        self.phase=phase="cal" if split=="dev" else "review"
        self.t=t
        self.z=z=load(t)
        self.ix=ix=rows(t,phase)
        self.base=z["p"][:,ix]
        self.off=z["off"][:,ix]
        self.slope=z["slope"][:,ix]
        self.plan=plan_for(t,split,stages)
        self.keys=tuple(self.plan[int(ix[0])])
        jobs={(i,uid) for i,arms in self.plan.items() for uids in arms.values() for uid in uids}
        self.scores=cache(t,phase,jobs)
        self.kind={uid:text(uid)["kind"] for _,uid in jobs}
        self.ref=z["pred"][:,ix]
        np.testing.assert_array_equal(self.classify(self.base),self.ref)

    def classify(self,p):
        return (self.off+self.slope*p).argmax(-1)

    def evidence(self,name,mode):
        if mode not in AXES:raise KeyError(mode)
        a=AXES.index(mode)
        x=np.zeros((BUDGET,*self.base.shape))
        for j,i in enumerate(self.ix.tolist()):
            for pos,uid in enumerate(self.plan[i][name]):
                x[pos,:,j]=self.scores[i,uid][a]
        return x

    def available(self,name):
        return np.array([len(self.plan[i][name]) for i in self.ix])

    def predict(self,name,mode="conditional",beta=1.,cap=np.log(3.),combine="sum"):
        x=self.evidence(name,mode)
        real=(np.ptp(x,axis=-1)>0).any(1)
        if combine=="sum":delta=x.sum(0)
        elif combine=="mean":delta=x.sum(0)/np.maximum(1,real.sum(0))[None,:,None]
        elif combine=="first":delta=x[0]
        elif combine=="agreement":
            # Opposing directions cannot both be treated as independent corroboration.
            top=np.argmax(x.mean(1),axis=-1)
            reject=real.all(0)&(top[0]!=top[1])
            delta=x.sum(0)
            delta[:,reject]=0.
        else:raise KeyError(combine)
        p=apply(self.base,delta,beta,cap)
        assert np.isfinite(p).all()
        return p,self.classify(p)
