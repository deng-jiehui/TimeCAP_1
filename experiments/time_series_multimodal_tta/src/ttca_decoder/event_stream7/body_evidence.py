"""Resolve missing numerical evidence using the actual body. No score-dependent search expansion."""
from stream_config import *
from expanded import retrieved,record
from passages import readable,MANIFEST,vector_table
from stream_base import load,support
from ask import folds
from analogs import compare
from embed import vec,formatted,clean
from search import query_for
from functools import lru_cache
from density import Density
from cohort import CONFIG
from scipy.spatial.distance import cdist
from collections import defaultdict


@lru_cache(maxsize=1)
def passages():
    return read(MANIFEST)["bodies"]


@lru_cache(maxsize=4096)
def matrix(uid,view):
    d=record(uid)
    assert readable(d)
    if view=="header":
        return np.array([vec(clean(d["headline"]))]),[(0,0)]
    assert view=="body"
    chunks=passages()[d["content"]]
    return np.stack([vector_table()[k] for _,_,k in chunks]),[(a,b) for a,b,_ in chunks]


def locate(uid,query,view):
    emb,bounds=matrix(uid,view)
    j=int(np.argmax(emb@query))
    return emb[j],bounds[j]


@lru_cache(maxsize=16)
def prior_panel(t,phase):
    if phase=="review":assert LOCK.exists() and not SCORE.exists()
    z=load(t)
    d,*_=support(t)
    _,m,ix=next(v for v in folds(t) if v[0]==phase)
    assert z["end"][m-1]<z["times"][ix[0]]
    model=Density(d,m,None,CONFIG)
    features=model.fit((0,1))[0]
    u=np.hstack([f.support for f in features])
    v=np.hstack([f.open(ix) for f in features])
    dist=cdist(v,u,metric="sqeuclidean")
    weights=np.stack([np.random.default_rng(s).exponential(size=(CONFIG.replicates,m)).mean(0) for s in SEEDS])
    return dict(zip(ix,dist,strict=True)),weights,d.y[:m],d.k


@lru_cache(maxsize=20)
def library(t,m,kind,view):
    # Include only past material from the same family. Each date can contribute at most once.
    hist={}
    first={}
    for j in range(m):
        for doc in retrieved(t,j,"fresh"):
            if doc["kind"]!=kind or not readable(doc):continue
            key=doc["content"]
            if key not in first:
                first[key]=j
                hist[key]=doc["uid"]
    if not hist:return None
    ids,content,vectors=[],[],[]
    for key,uid in hist.items():
        a,_=matrix(uid,view)
        vectors.extend(a)
        ids.extend([first[key]]*len(a))
        content.extend([key]*len(a))
    return np.asarray(ids),np.array(content),np.stack(vectors)


@lru_cache(maxsize=4000)
def observe(t,phase,i,uid,request,view):
    """Match this query to a passage, compare that fact with prior dated passages and the same prior support."""
    prior,w,y,k=prior_panel(t,phase)
    d=record(uid)
    assert request and i in prior
    query=vec(formatted(request))
    fact,bounds=locate(uid,query,view)
    training=library(t,len(y),d["kind"],view)
    empty=np.zeros((len(SEEDS),k))
    if training is None:return empty,bounds,0
    ids,content,v=training
    # One current document. Past articles are training examples, never additional current reads.
    # The whole past article is held out if it is the one that was just retrieved.
    relevant=v@query
    idx=np.flatnonzero(content!=d["content"])
    if not len(idx):return empty,bounds,0
    starts=np.lexsort((idx,-relevant[idx],ids[idx]))
    idx=idx[starts]
    top=idx[np.r_[True,ids[idx[1:]]!=ids[idx[:-1]]]]
    saved=ids[top]
    assert len(np.unique(saved))==len(saved)
    if len(saved)<2:return empty,bounds,len(saved)
    gap=1.-v[top]@fact
    evidence=compare(y[saved],prior[i][saved],gap,w[:,saved],k)[0]
    return evidence,bounds,len(saved)


def narrative(t,phase,i,uid,method,view):
    assert method in ("auto","counter")
    request=query_for(t,i,method,"dev" if phase=="cal" else "review")
    return observe(t,phase,i,uid,request,view)
