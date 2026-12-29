"""Conditional likelihood shifts. Preserve all reusable original responses and their provenance."""
from local_history import *
from release_index import options,page,pieces,CATALOGUE,readable,EXTENSIONS
from analogs import informative,compare,MODES,correspondence
from passages import vector_table
from reader import apply
from replay import LOSS_CAP
from scipy.spatial.distance import cdist
from unittest.mock import patch
import body_evidence as prose
import analogs

MEASURED=RUN/"responses"
STRENGTH=.5
OLD_MATRIX=prose.matrix


def reference(t,phase):
    m,a,_=parts(t)
    return {"practice":3*m//5-1,"cal":m,"later":a.stop}[phase]


@lru_cache(maxsize=21)
def context(t,phase):
    m=reference(t,phase)
    z=state(t)
    d,*_=inputs(t)
    ix=locations(t,phase)
    assert z["end"][m-1]<min(z["times"][ix])
    u=Density(d,m,None,CONFIG).fit((0,1))[0]
    known=np.hstack([f.support for f in u])
    current=np.hstack([f.open(ix) for f in u])
    gap=cdist(current,known,metric="sqeuclidean")
    weights=np.stack([np.random.default_rng(s).exponential(size=(CONFIG.replicates,m)).mean(0) for s in SEEDS])
    return dict(zip(ix,gap,strict=True)),weights,d.y[:m],d.k,d.target[:m]


def available_cache(t,phase):
    cached={}
    if phase=="later":return cached
    for f in sorted((OUT/"analogue").glob("*/"+phase+"/"+t+"/*.json")):
        info=read(f)
        assert info["code"]==sha(Path(analogs.__file__)) and info["data"]==sha(f.with_suffix(".npz"))
        with np.load(f.with_suffix(".npz"),allow_pickle=False) as z:
            for k,lr in zip(info["jobs"],z["lr"],strict=True):
                cached[tuple(k)]=lr[MODES.index("level")]
    return cached


def prepare(t,phase):
    f=MEASURED/phase/(t+".json")
    if f.exists():return
    if phase=="later":assert FROZEN.exists() and not SUMMARY.exists()
    start=monotonic()
    ix=locations(t,phase)
    standard=available_cache(t,phase)
    saved={}
    unknown=defaultdict(list)
    for i in ix:
        for d in options(t,i):
            if not d["level"]:continue
            k=(int(i),d["uid"])
            if k in standard:saved[k]=standard[k]
            else:unknown[d["source"]].append(k)
    reused=len(saved)
    ctx,w,y,k,target=context(t,phase)
    for src,requests in unknown.items():
        history={}
        for j in range(len(y)):
            match=[x for x in options(t,j) if x["source"]==src and x["level"]]
            assert len(match)<=1
            if match:history[j]=match[0]["level"]
        ids=np.array(list(history),int)
        blank=np.zeros((len(SEEDS),k))
        if len(ids)<2:
            for req in requests:saved[req]=blank
            continue
        prior=np.array(list(history.values()),float)
        current=np.array([page(uid)["level"] for _,uid in requests],float)
        delta=informative(prior,target[ids],current)
        for a,req in enumerate(requests):
            saved[req]=blank if delta is None else compare(y[ids],ctx[req[0]][ids],delta[a],w[:,ids],k)[0]
    order=sorted(saved)
    assert len(saved)==sum(bool(d["level"]) for i in ix for d in options(t,i))
    v=np.stack([saved[r] for r in order]) if order else np.empty((0,len(SEEDS),k))
    assert np.isfinite(v).all()
    sig=save_npz(f.with_suffix(".npz"),lr=v)
    publish(f,dict(code=sha(Path(__file__)),catalogue=sha(CATALOGUE),reused=reused,prefix=len(y),
           rows=order,output=sig,utc=utc(),seconds=monotonic()-start))
    print(utc(),phase,t,len(order),"reused",reused,flush=True)


@lru_cache(maxsize=21)
def effects(t,phase):
    f=MEASURED/phase/(t+".json")
    info=read(f)
    assert info["output"]==sha(f.with_suffix(".npz")) and info["catalogue"]==sha(CATALOGUE)
    assert info["code"]==sha(Path(__file__)) and reference(t,phase)==info["prefix"]
    with np.load(f.with_suffix(".npz"),allow_pickle=False) as z:
        return {tuple(row):v for row,v in zip(info["rows"],z["lr"],strict=True)}


@lru_cache(maxsize=2000)
def encoded(uid,view):
    if uid in pieces():
        doc=page(uid)
        if view=="header":return np.array([vec(clean(doc["headline"]))]),[(0,0)]
        cut=pieces()[uid]
        return np.stack([vec(doc["body"][i:j]) for i,j in cut]),cut
    return OLD_MATRIX(uid,view)


@lru_cache(maxsize=12000)
def shift(t,phase,i,uid,request,mask=False):
    if not uid or mask:return np.zeros_like(state(t)["p"][:,i])
    d=page(uid)
    if not readable(d):
        assert d["level"]
        return effects(t,phase)[i,uid]
    # Only the currently requested record changes. Historical documents are the same train prefix.
    with patch.multiple(prose,matrix=encoded,record=page,
              prior_panel=lambda a,b:context(a,b)[:4]):
        # Historical library rows can include early documents replaced in the new numeric pool;
        # only plain news and notices request passage comparisons.
        return prose.observe(t,phase,i,uid,request,"body")[0]


def prediction(t,phase,i,uid,q,mask=False):
    p=state(t)["p"][:,i]
    v=shift(t,phase,i,uid,q,mask)
    return apply(p,v,STRENGTH,LOSS_CAP)


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("stages",nargs="+",choices=PHASES)
    for phase in p.parse_args().stages:
        for t in TASKS:prepare(t,phase)
