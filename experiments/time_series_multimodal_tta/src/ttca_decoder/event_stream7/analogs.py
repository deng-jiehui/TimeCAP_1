"""Event-conditioned historical analogues compared with the exact same support before the read."""
from stream_config import *
from stream_base import load,support
from ask import folds
from build_bank import candidates
from reader import AXES
from embed import vec,semantic
from inputs import clean
from cohort import CONFIG
from density import Density
from functools import lru_cache
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

MODES=("joint","marginal","level","delta","meaning","header")


def informative(f,prior,queries):
    """Fit each descriptor's empirical CDF on prior observations alone. Match its quantile."""
    valid=np.isfinite(f)
    use=valid.any(0)
    if not use.any():return None
    raw=np.concatenate([f[:,use],queries[:,use]])
    x=np.full_like(raw,np.nan)
    for j in range(raw.shape[1]):
        a=raw[:len(f),j]
        ordered=np.sort(a[np.isfinite(a)])
        if len(ordered)<2 or ordered[-1]==ordered[0]:continue
        current=raw[:,j]
        ok=np.isfinite(current)
        left=np.searchsorted(ordered,current[ok])
        right=np.searchsorted(ordered,current[ok],"right")
        x[ok,j]=(left+right)/(2*len(ordered))
    ix=np.isfinite(x[:len(f)]).any(0)
    if not ix.any():return None
    training=x[:len(f),ix]
    query=x[len(f):,ix]
    # Multichannel measure, modest preference for support association above the sampling floor.
    a=np.nan_to_num(training-.5)
    target=prior-prior.mean()
    square=(target@a)**2/np.maximum(1.e-10,(target@target)*(a*a).sum(0))
    extra=np.maximum(0.,square-1/max(1,len(a)-1))
    wt=extra+1./(len(a)*a.shape[1])
    wt/=wt.sum()
    pages=[]
    for row in query:
        active=np.isfinite(training)&np.isfinite(row)
        dist=np.nansum((training-row)**2*wt,axis=1)
        mass=active@wt
        pages.append(np.divide(dist,mass,out=np.full(len(dist),np.nan),where=mass>0))
    return np.array(pages)


def neighborhood(dist):
    """Parameter-free local weights, effective support of order sqrt(n). Ties get equal weight."""
    valid=np.isfinite(dist)
    a=np.zeros_like(dist)
    if valid.sum()>0:
        r=rankdata(dist[valid],method="average")
        a[valid]=np.exp(-(r-1)/np.sqrt(len(r)))
    return a


def correspondence(groups,doc,level):
    for item in groups:
        if level=="quantitative" and item["source"]==doc["source"] and item["level"]:return item
        if level=="narrative" and item["kind"]==doc["kind"]:return item
    return None


def fields(doc,how):
    if how=="header":return vec(clean(doc["headline"]))
    if how=="meaning" or not doc["level"]:return vec(semantic(doc))
    raw=np.asarray(doc["level"],float)
    delta=np.asarray(doc["change"],float)
    if how=="delta":return delta
    if how=="level":return raw
    return np.r_[raw,delta]


def compare(y,context,dist,weights,k):
    ok=np.isfinite(dist)
    out=np.zeros((2,len(weights),k))
    if ok.sum()<2 or not np.ptp(dist[ok]):return out
    truth=np.eye(k)[y[ok]]
    uniform=np.ones(len(truth))
    proximity=neighborhood(context[ok])
    match=neighborhood(dist[ok])
    for h,w in enumerate(weights[:,ok]):
        prior=(w@truth+1)/(w.sum()+k)
        def posterior(m):
            # Fixed total concentration lets a change arise solely from matched observations.
            count=np.sqrt(len(truth))
            v=m*w
            m=v*(count/max(v.sum(),1.e-12))
            return (m@truth+prior)/(count+1.)
        for j,ref in enumerate((proximity,uniform)):
            joint=ref*match if j==0 else match
            out[j,h]=np.log(posterior(joint)/posterior(ref))
    return out


def contrast(t,phase,jobs,all_docs=None):
    if not jobs:return {}
    all_docs=all_docs or candidates(t)
    z=load(t)
    d,*_=support(t)
    _,m,ix=next(v for v in folds(t) if v[0]==phase)
    assert z["end"][m-1]<z["times"][ix[0]]
    assert all(i in ix for i,_ in jobs)
    assert m<=len(d.y)
    # Common predictor's support and all corresponding pre-search query features.
    model=Density(d,m,None,CONFIG)
    base=model.fit((0,1))[0]
    u=np.hstack([f.support for f in base])
    v=np.hstack([f.open(ix) for f in base])
    gap=cdist(v,u,metric="sqeuclidean")
    weights=np.stack([np.random.default_rng(seed).exponential(size=(CONFIG.replicates,m)).mean(0) for seed in SEEDS])
    similarity={i:r for i,r in zip(ix,gap,strict=True)}
    forecasts={p:np.zeros((len(MODES),len(SEEDS),d.k)) for p in jobs}
    issued={p:next(x for x in all_docs[p[0]] if x["uid"]==p[1]) for p in jobs}
    for how in MODES:
        if how=="marginal":continue
        buckets=defaultdict(list)
        for job,item in issued.items():
            if how in ("meaning","header") or not item["level"]:
                buckets["narrative",item["kind"]].append(job)
            else:buckets["quantitative",item["source"]].append(job)
        for (key,name),requests in buckets.items():
            if key=="narrative" and how not in ("meaning","header"):continue
            first=issued[requests[0]]
            examples={j:s for j in range(m) if (s:=correspondence(all_docs[j],first,key)) is not None}
            ids=np.array(list(examples),int)
            if len(ids)<2:continue
            known=np.array([fields(s,how) for s in examples.values()])
            opened=np.array([fields(issued[p],how) for p in requests])
            if key=="quantitative":
                delta=informative(known,d.target[ids],opened)
                if delta is None:continue
            else:delta=1.-opened@known.T
            for job,x in zip(requests,delta,strict=True):
                lr=compare(d.y[ids],similarity[job[0]][ids],x,weights[:,ids],d.k)
                forecasts[job][MODES.index(how)]=lr[0]
                if how=="joint":forecasts[job][1]=lr[1]
    for req,item in issued.items():
        if not item["level"]:
            forecasts[req][0:2]=forecasts[req][MODES.index("meaning")]
        if any(str(field).endswith(item["source"]) for field in z["fields"]):
            forecasts[req][0:2]=forecasts[req][MODES.index("delta")]
            forecasts[req][MODES.index("level")]=0.
    return forecasts


def guarded(t,phase,jobs,ext=False):
    if phase=="review":assert LOCK.exists()
    if ext:
        from expanded import combined,verify,additional
        old=[pair for pair in jobs if pair[1] not in additional()]
        if old:
            cached=guarded(t,phase,old)
            rest=set(jobs)-set(old)
            if rest:cached.update(guarded(t,phase,rest,True))
            return cached
        docs=combined(t)
        version=verify()
    else:docs,version=candidates(t),"initial"
    folder=OUT/"analogue"/version[:16]/phase/t
    folder.mkdir(exist_ok=True,parents=True)
    existing={}
    for note in sorted(folder.glob("*.json")):
        packet=read(note)
        assert packet["code"]==sha(Path(__file__)) and packet["data"]==sha(note.with_suffix(".npz"))
        with np.load(note.with_suffix(".npz"),allow_pickle=False) as z:
            for req,v in zip(packet["jobs"],z["lr"],strict=True):existing[tuple(req)]=v
    missing=sorted(set(jobs)-existing.keys())
    if missing:
        start=monotonic()
        new=contrast(t,phase,missing,docs)
        p=folder/digest(missing)
        sig=save_npz(p.with_suffix(".npz"),lr=np.stack([new[k] for k in missing]))
        publish(p.with_suffix(".json"),dict(code=sha(Path(__file__)),version=version,data=sig,jobs=missing,
                         seconds=monotonic()-start,utc=utc()))
        existing.update(new)
    return {k:existing[k] for k in jobs}
