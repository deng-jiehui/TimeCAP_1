"""Align search volume across strategies using only information recorded before evaluation."""
from functools import lru_cache
import numpy as np
from scipy.special import softmax
from study_config import RUN, sha, read
from effects import centered
from trajectories import load


@lru_cache(1)
def index():
    with np.load(RUN/"features/vectors.npz",allow_pickle=False) as z:
        vec=z["docs"]
    return vec,np.array([d["ts"] for d in read(RUN/"index/docs.json")])


def auto_one(t,branch,state,times):
    """The marginal, single-article broad control. Does not run a model again."""
    x,when=index()
    params=load("pilot",t,"reader")
    slot=branch["slots"][:,3]
    ok=slot>=0
    age=(times[ok]-when[slot[ok]])/3600
    assert np.all((age>0)&(age<=336))
    a=np.column_stack([x[slot[ok]],np.exp(-age/24),np.exp(-age/(24*7))])
    local=np.zeros_like(branch["base"])
    local[ok]=centered(np.clip(((a-params["loc"])@params["coef"])/params["rate"],-1.,1.))
    direct=np.zeros_like(local)
    prob=softmax(state["evidence"][ok,3].astype(float),-1)[:,:-1]
    direct[ok]=centered(prob)*2
    return dict(local=local,direct=direct,joint=(local+direct)/2)


def accesses(slots):
    n=len(slots)
    a,b,c,d,e=(slots>=0).astype(int).T
    return np.stack([a,a+b,a+c,d+e,np.zeros(n,int)],axis=1)


def volume(slots,actions):
    return accesses(slots)[np.arange(len(slots)),actions]


def same_count(z,one,reader,actions):
    slots=z["slots"]
    size=volume(slots,actions)
    assert np.all(size<=accesses(slots)[:,3])
    v=np.stack([np.zeros_like(z["base"]),one[reader],z[reader][:,3]],axis=1)
    return v[np.arange(len(size[0])),size]
