"""Input adapters by measurement schema. The classifier receives no task or domain identifiers."""
import numpy as np
from bias_calendar import tokyo_sessions


def design(d,s,now=False):
    x=d.x.astype(float)
    n=len(x)
    # Fixed feature types: signed current displacement, context, scale and past innovations.
    if d.group=="finance":
        # Both market tasks have the same 20 observations, on the US clock.
        col=0 if d.ds.endswith("500") else 2
        r=100*np.diff(np.log(x[:,:,[col,0]]),axis=1)
        hist=r[:,:,0]
        a,b=hist[:,-1],r[:,-1,1]
        vix=x[:,-1 if now else -2,1]
        assert (vix>0).all()
        # The target column and local calendar are properties of the instrument.
        sessions=tokyo_sessions(s.cut,d.dates) if col==2 else np.ones(n)
        context=np.c_[np.log(vix),sessions,sessions==0]
        shock=np.c_[a,b-a]
        if s.events.shape[1]:
            assert (s.issued<=s.cut[:,None]).all() and (s.cut<d.dates).all()
        # Use every existing factor, without picking different ETF indices per instrument.
        external=s.events
    elif d.group=="weather":
        hist=np.diff(x[:,:,0],axis=1)
        context=d.compact
        shock=np.c_[hist[:,-1],x[:,-1,1]-x[:,-6,1]]
        external=np.c_[s.events,s.ok]
    elif d.group=="healthcare":
        hist=np.diff(x[:,:,3],axis=1)
        context=np.c_[s.p,np.sign(s.p)]
        shock=np.c_[hist[:,-1],x[:,-1,3]-x[:,-4,3]]
        external=s.events
    else:
        raise ValueError("Unknown measurement schema")
    scale=np.c_[np.log1p(hist.std(1)),np.log1p(hist[:,-5:].std(1))]
    return context,shock,scale,external


def histories(x,dates,days=12):
    # The original mortality files can be out of order. Never carry updates across an inversion.
    t=dates.astype("datetime64[D]")
    edges=np.r_[0,np.cumsum(np.diff(t).astype(int)<=0)]
    ii=np.arange(len(x))[:,None]-np.arange(days)[None,:]
    valid=(ii>=0)&(edges[ii.clip(min=0)]==edges[:,None])
    weights=.67**np.arange(days)
    return (x[ii.clip(min=0)]*(valid*weights)[:,:,None]).sum(1)


def transform(parts,dates,tr,variant="full"):
    context,shock,scale,external=parts
    if variant=="history":
        external=external*0
    if variant=="weak":
        context=context*0
    if variant=="level":
        shock,scale,external=shock*0,scale*0,external*0
    signed=np.c_[shock,external]
    memory=histories(signed,dates)
    if variant=="single":
        memory=memory*0
    centered=np.c_[signed,memory]
    def z(v):
        ref=v[tr]
        return ((v-ref.mean(0))/np.maximum(ref.std(0),1e-6)).clip(-4,4)
    h=z(centered)
    strength=z(np.abs(centered))
    if variant=="symmetric":
        h=h*0
    if variant=="linear":
        strength=strength*0
    # Same group normalization applies to all measurement sets.
    x=np.c_[z(context),z(scale),h,strength]
    assert np.isfinite(x).all()
    return x

