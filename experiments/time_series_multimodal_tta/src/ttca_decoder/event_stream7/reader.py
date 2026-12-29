"""Shared conditional evidence readout. Training prefixes only; no dataset-dependent forecast rule."""
from stream_config import *
from stream_base import support,load
from ask import folds
from build_bank import candidates,NOTE
from embed import semantic,vec,INDEX
from inputs import clean
from density import Density,Deferred
from cohort import CONFIG
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
from scipy.linalg import cho_factor,cho_solve,eigh
from scipy.special import softmax
from scipy.special import stdtr

# Each likelihood is assessed both against the untouched prior and the same model at zero innovation.
AXES=("content","conditional","levels","changes","headline","direct","language")
EFFECTS=OUT/"effects"


def width(a):
    return np.max(a,axis=-1,keepdims=True)-np.min(a,axis=-1,keepdims=True)


def apply(p,shift,beta,cap):
    """Only actual information can change a forecast, and only by a bounded odds multiplier."""
    shift=shift*beta
    step=shift/np.maximum(1.,width(shift)/cap)
    value=softmax(np.log(p)+step,axis=-1)
    return np.where(width(step)>0,value,p)


def forecast(cuts,model,fit,background,x):
    # Compare a measured value against the training center inside the same fitted predictor.
    _,beta,noise,unc=fit
    loc=model.offset+x@beta[background.shape[1]:]+background@beta[:background.shape[1]]
    nu=model.cfg.df
    scatter=background@unc[:background.shape[1]]+x@unc[background.shape[1]:]
    scale=noise*np.sqrt((nu-2)/nu)*np.exp(np.tanh(scatter))
    cdf=stdtr(nu,(cuts-loc[:,None])/scale[:,None])
    return np.diff(cdf,axis=1,prepend=0.,append=1.).clip(1.e-12,1.)


def project(a,x,m):
    """PCA of archived public text, fitted on occupied support slots only."""
    keep=np.isfinite(a[:,0])
    if keep.sum()<2:return np.full((len(a)+len(x),1),np.nan)
    center=a[keep].mean(0)
    value=a[keep]-center
    rank=min(CONFIG.text_dim,len(value)-1)
    v,u=eigh(value@value.T,subset_by_index=(len(value)-rank,len(value)-1))
    basis=value.T@u/np.sqrt(v.clip(1.e-10))
    return (np.vstack([a,x])-center)@basis


def residual(a,b,m):
    out=np.empty_like(a)
    for j in range(a.shape[1]):
        visible=np.isfinite(a[:m,j])
        if not visible.any():
            out[:,j]=np.nan
            continue
        center=a[:m,j][visible].mean()
        x=b[:m][visible]
        coef=cho_solve(cho_factor(x.T@x+CONFIG.precision*np.eye(x.shape[1])),
                       x.T@(a[:m,j][visible]-center))
        out[:,j]=a[:,j]-center-b@coef
    return out


def field(d,mode):
    if mode=="headline":return vec(clean(d["headline"]))
    if mode=="language":return vec(semantic(d))
    level=np.array(d["level"],float)
    change=np.array(d["change"],float)
    if mode=="levels":return level
    if mode=="changes":return change
    return np.r_[level,change]


def family(d,mode):
    if mode=="headline":return ("titles","all")
    if mode=="language" or not d["level"]:return ("text",d["kind"])
    return ("measures",d["source"])


def get_arrays(prior,queries,key,mode):
    text=key[0]!="measures"
    if text and mode!="headline":mode="language"
    q=np.array([field(d,mode) for d in queries],float)
    if q.shape[1]==0:return None
    history=np.full((len(prior),q.shape[1]),np.nan)
    for i,group in enumerate(prior):
        known=[d for d in group if family(d,mode if key[0]!="text" else "language")==key]
        # For readouts consuming unstructured material, only the latest archived item of that
        # family at each past origin is a support example. Do not duplicate labels for longer lists.
        if known:history[i]=field(known[0],mode)
    if not np.isfinite(history).any():return None
    return project(history,q,len(prior)) if text else np.vstack([history,q])


def contrast(model,history,opened,rows,a,prior):
    m=model.m
    deferred=Deferred(a,np.vstack([model.cuts[:m],model.cuts[rows]]),m,model.target,model.w)
    if not np.any(deferred.support):return np.zeros_like(prior),np.zeros_like(prior)
    # Give each fit its own independent temporary field, shared across read requests.
    model.tools.append(deferred)
    try:
        fitted=model.fit((0,1,2))
        measured=deferred.open(np.arange(m,len(a)))
        actual=forecast(model.cuts[rows],model,fitted,opened,measured)
        empty=forecast(model.cuts[rows],model,fitted,opened,np.zeros_like(measured))
        lr=np.log(actual/empty)
        direct=np.log(actual/prior)
        missing=~(np.isfinite(a[m:])).any(1)
        lr[missing]=direct[missing]=0.
        return lr,direct
    finally:
        model.tools.pop()
        model.cache.pop(((0,1,2),True),None)


def learn(t,phase,requests):
    """requests is a sequence of (row, eligible document ID). Never takes evaluation answers."""
    tag,m,ix=next(v for v in folds(t) if v[0]==phase)
    docs=candidates(t)
    d,*_=support(t)
    z=load(t)
    assert z["end"][m-1]<z["times"][ix[0]]
    assert len(requests)==len(set(requests)) and all(i in set(ix) for i,_ in requests)
    selected=[next(doc for doc in docs[i] if doc["uid"]==uid) for i,uid in requests]
    indices=np.array([i for i,_ in requests],int)
    result=np.zeros((len(requests),len(AXES),len(SEEDS),d.k))
    models=[Density(d,m,s,CONFIG) for s in SEEDS]
    mat=[]
    for model in models:
        fields=model.fit((0,1))[0]
        train=np.hstack([f.support for f in fields])
        opened=np.hstack([f.open(indices) for f in fields])
        mat.append((train,opened))
    for mode in ("content","levels","changes","headline","language"):
        groups=defaultdict(list)
        for pos,doc in enumerate(selected):
            groups[family(doc,mode)].append(pos)
        for key,where in groups.items():
            if key[0]=="text" and mode!="language":continue
            values=get_arrays(docs[:m],[selected[j] for j in where],key,mode)
            if values is None:continue
            real=indices[where]
            for s,(model,(history,opened)) in enumerate(zip(models,mat,strict=True)):
                p=z["p"][s,real]
                raw,direct=contrast(model,history,opened[where],real,values,p)
                result[where,AXES.index(mode),s]=raw
                if mode=="content":
                    matrix=np.vstack([history,opened[where]])
                    cond=residual(values,matrix,m)
                    result[where,AXES.index("conditional"),s]=contrast(model,history,opened[where],real,cond,p)[0]
                    result[where,AXES.index("direct"),s]=direct
    for j,doc in enumerate(selected):
        if not doc["level"]:
            for mode in ("content","conditional","direct"):
                result[j,AXES.index(mode)]=result[j,AXES.index("language")]
        elif any(str(name)==doc["source"] or str(name).endswith(" "+doc["source"]) for name in z["fields"]):
            # If the latest release is already fixed context, open only its newly computed difference.
            result[j,AXES.index("levels")]=0
            for mode in ("content","conditional","direct"):result[j,AXES.index(mode)]=result[j,AXES.index("changes")]
    assert np.isfinite(result).all()
    return result


def cache(t,phase,requests):
    path=EFFECTS/phase/t
    path.mkdir(parents=True,exist_ok=True)
    meta=dict(index=sha(NOTE),base=sha(SCREEN),reader=sha(Path(__file__)),
              vectors=sha(INDEX/"initial_dev.json"),seeds=list(SEEDS),axes=list(AXES))
    known={}
    for note in sorted(path.glob("*.json")):
        data=read(note)
        assert data["config"]==meta and data["matrix"]==sha(note.with_suffix(".npz"))
        with np.load(note.with_suffix(".npz"),allow_pickle=False) as z:
            for pair,scale in zip(data["requests"],z["lr"],strict=True):
                assert tuple(pair) not in known
                known[tuple(pair)]=scale
    missing=sorted(set(requests)-known.keys())
    if missing:
        start=monotonic()
        value=learn(t,phase,missing)
        key=digest(missing)
        matrix=save_npz(path/(key+".npz"),lr=value)
        publish(path/(key+".json"),dict(matrix=matrix,requests=missing,config=meta,seconds=monotonic()-start,utc=utc()))
        known.update(zip(missing,value,strict=True))
    return {pair:known[pair] for pair in requests}
