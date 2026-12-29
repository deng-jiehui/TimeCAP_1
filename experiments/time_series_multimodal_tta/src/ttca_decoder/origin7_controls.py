"""Paired baselines, refitted on exactly the same training rows as the new model."""
from types import SimpleNamespace
import numpy as np
import torch
from origin7_inputs import as_tensor,source
from origin7_law import design,ones,finite_fit
from origin7_market import market_fields
from origin7_exposure import readings,pca
from paper_evidence import history,align
import asof_inputs as ai
import asof_model as am
import mass_features as mf
from interval_law import inputs
import torch.nn.functional as F


def raw_features(d):
    """Fixed fields. The numerical control retains the numbers printed in the zone text."""
    if d.group=='weather':
        f=d.forecast
        native=readings(d.xn)
        pct=torch.where(f.amount>=0,f.amount,f.point)
        core=[native,f.mos,f.amount_mos,f.mos_old,f.guidance,pct,(pct>=0).double()]
        issued=pca(f.raw,f.present.bool(),d.m)
        extra=[f.rain,f.coverage,f.wet,f.snow,f.lo,f.hi,
               issued.sum(1)/f.present.sum(1,keepdim=True).clamp_min(1.)]
    elif d.group=='finance':
        _,scale,center,spread=market_fields(d)
        left,right=d.xn[:,:-1],d.xn[:,1:]
        # The raw panel contains a negative crude future. This signed return
        # avoids an undefined logarithm while retaining the actual observation.
        r=2*(right-left)/(right.abs()+left.abs()).clamp_min(1.e-8)
        assert torch.isfinite(r).all()
        native=torch.cat([center,spread,r[:,-1,:],scale[:,None],d.sessions[:,None]],1)
        # Keep the observed proxy difference and the whole proxy return history through t.
        core=[native,d.events,d.avail,d.intraday]
        extra=[]
    else:
        s=d.xn[:,:,3]
        gap=s[:,-1]-d.boundary
        native=torch.stack([gap,gap.sign(),s[:,-1]-s[:,-2],s[:,-1]-s[:,-4],
                            s.diff(1).std(1,unbiased=False)],1)
        core=[native,d.events,d.avail]
        extra=[]
    h=d.text[:,None]
    text=pca(h,torch.ones(h.shape[:2],dtype=torch.bool,device=d.device),d.m).squeeze(1)
    return dict(domain=native,numeric=torch.cat(core,1),direct=torch.cat([*core,*extra,text],1))


def classifier(d,x,seed):
    torch.manual_seed(seed)
    f=ones(design(x,d.m))
    def loss(w):
        return F.cross_entropy(f[:d.m]@w,d.y,reduction='sum')+5.*w[1:].square().sum()
    w,objective=finite_fit(.001*torch.randn(f.size(1),d.k,dtype=f.dtype,device=d.device),loss)
    return (f@w).softmax(-1),dict(objective=objective,weights=w.tolist(),C=.1)


def old_inputs(d):
    """Recreate the earlier as-of inputs on the short chronological prefix, no old predictions."""
    t=SimpleNamespace(ds=d.ds,group=d.group,x=d.x,tr=d.tr,dates=d.dates,ids=d.ids,train_y=d.target)
    t.compact,actual=history(t)
    s=align(t,source(d.ds))
    if t.group=='weather':
        kind,xx='occurrence',ai.weather(t,s)
    elif t.group=='healthcare':
        kind,xx=ai.encode(t,s,{})
    else:
        _,vol,n=inputs(t,s)
        late=d.intraday.cpu().numpy()
        if d.delayed:
            local=100*np.log(t.x[:,-1,2]/t.x[:,-2,2])
            us=100*np.log(t.x[:,-1,0]/t.x[:,-2,0])
            daily=100*np.log1p(s.events[:,1:4]/100)
            def hedge(a):return .5*(a[:,0]+a[:,1]-a[:,2])
            gap=hedge(daily)-local
            slots=np.c_[gap-hedge(late),hedge(late),-daily[:,2]+late[:,2],-late[:,2]]
            kind,xx='delayed',dict(base=local[:,None],scale=vol,sessions=n,
                                    events=np.c_[us,gap,-daily[:,2]],slots=slots)
        else:
            parts=mf.design(t,s)
            kind,xx='synchronous',dict(base=mf.transform(parts,t.dates,t.tr,'history'),
                    events=mf.transform(parts,t.dates,t.tr),curve=ai.vol_curve(s.cut),
                    calendar=ai.calendar_features(t.dates,s.cut),
                    slots=np.c_[np.abs(late.mean(1)),late.std(1)])
    return kind,{k:as_tensor(d,a) for k,a in xx.items()},as_tensor(d,actual)


def prior(d,inp,seed):
    kind,xx,actual=inp
    state={}
    dist=am.model(kind,xx,d.m,seed,'main',state,d.y,actual)
    if kind=='occurrence':
        # Previously specified fixed non-eligible setting, without re-selection.
        dist=am.combine(dist,0.)
    p=dist[d.c-d.m:]
    act=am.decide(kind,p,d.b-d.c) if d.n>d.b else p.argmax(1)
    return p,act,state
