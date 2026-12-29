"""Issued-language and numeric interval measurements of an unobserved event.

Only exact IDs in the TimeCAP weather tasks. The event is a wet day at
the original location. There are no hour-level supervision or station labels.
"""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from origin7_law import finite_fit,design,ones
from bound_law import readings

C=.1
LATENT=16
H=24


def pca(t,mask,m,k=LATENT):
    # Coefficients are trained only on the first m days' actually issued clauses.
    train=t[:m][mask[:m]]
    assert train.size(0)>k
    mean=train.mean(0)
    v=(train-mean)
    cov=v.T@v
    _,basis=torch.linalg.eigh(cov)
    proj=(t-mean)@basis[:,-k:]
    sd=proj[:m][mask[:m]].std(0,unbiased=False).clamp_min(1.e-9)
    return (proj/sd).clamp(-5.,5.)*mask[:,:,None]


def lifted(q):
    # All printed percentages are rounded. Half a count keeps both endpoints finite.
    return -torch.log1p(-(100.*q+.5)/101.)


def operator(q,lo,hi,present):
    """M-proportional allocation inside each segment, neutral continuation outside the day.

    lambda' minimizes KL(lambda'||lambda) at a fixed segment total.
    lambda is per-hour and strictly positive. Impose only the report mass
    inside the UTC target. A missing clause has a zero update, not zero event risk.
    """
    hour=torch.arange(H,device=q.device)
    mask=((hour[None,None,:]>=lo[:,:,None]) & (hour[None,None,:]<hi[:,:,None]))
    record=mask.double()*present[:,:,None]
    assert (record.sum(1)<=1).all()
    local=(record*q[:,None,:]).sum(2)
    outside=(hi-lo-record.sum(2)).clamp_min(0)
    total=local+outside*q.mean(1,keepdim=True)
    share=(local/total.clamp_min(1.e-12))
    assert share.min()>=0 and share.max()<=1.
    return record,total,share


def gather(mask,f):
    return mask.transpose(1,2)@f


def evidence(d,kind):
    r=d.forecast
    avail=r.present.bool()
    literal=torch.where(r.amount>=0,r.amount,r.point)
    has=(literal>=0)&avail
    numerals=kind not in ('no_amount','no_zfp','mos_only')
    words=kind not in ('no_language','no_zfp','mos_only')
    which=kind not in ('no_language','no_taf','mos_only')
    slot=(torch.arange(H,device=d.device)//6)
    prior=lifted(r.mos[:,slot])/6
    mask,total,share=operator(prior,r.lo,r.hi,r.present)
    target=lifted(literal.clamp_min(0.)/100.)
    # At the reference forecast, this is the exact log hazard difference induced
    # by a proportional adjustment. No update when the measurement is already met.
    delta=torch.where(has,(target/total.clamp_min(1.e-12)).log(),0.)
    numeric=[prior.log(),r.mos[:,slot],r.amount_mos[:,slot],(r.mos-r.mos_old)[:,slot],
             r.guidance[:,slot]]
    annotated=[]
    if numerals:
        annotated.extend([delta,has.double()])
    if words:
        # Every number and percent unit was removed upstream.
        t=pca(r.masked,avail,d.m)
        annotated.extend([r.wet,r.snow,*t.unbind(2)])
    if annotated:
        data=torch.stack(annotated,-1)
        if kind=='raw':
            # Same measured quantities. Give every hour the pooled text, without
            # segment assignment or an exposure correction for explicit figures.
            data[:,:,0]=torch.where(has,target,0.)
            data=data.sum(1,keepdim=True)/r.present.sum(1)[:,None,None].clamp_min(1.)
            data=data.expand(-1,H,-1)
        else:
            data=gather(mask,data)
        numeric.extend(data.unbind(2))
    if which:
        numeric.extend([(r.rain*r.coverage)[:,slot],r.coverage[:,slot]])
    f=torch.stack(numeric,2)
    if kind=='stale':
        f=torch.cat([f[:1],f[:-1]])
    # No numeric coefficient is determined from calibration or terminal outcomes.
    f=design(f.flatten(0,1),d.m*H).reshape_as(f)
    return f,dict(numerals=numerals,words=words,taf=which,mode=kind)


def fit_event(d,f,seed):
    """Shared hourly log intensities with survival likelihood of a day-level event."""
    m=d.m
    torch.manual_seed(seed)
    f=torch.cat([f,torch.ones_like(f[:,:,:1])],2)
    w=.001*torch.randn(f.shape[-1],device=f.device,dtype=f.dtype)
    prev=(d.y.double().mean()).clamp(1.e-6,1-1.e-6)
    w[-1]=(-torch.log1p(-prev)/H).log()
    def risk(w,x):
        return (x@w).clamp(-30.,15.).exp().sum(-1)
    def objective(w):
        hazard=risk(w,f[:m])
        wet=-torch.expm1(-hazard)
        return torch.where(d.y==0,hazard,-wet.log()).sum()+.5/C*w[:-1].square().sum()
    w,loss=finite_fit(w,objective)
    return -torch.expm1(-risk(w,f)),dict(weight=w.tolist(),loss=loss)


def sensor_model(d,f,seed):
    torch.manual_seed(seed)
    x=ones(design(f,d.m))
    def objective(w):
        return F.binary_cross_entropy_with_logits(x[:d.m]@w,d.y.double(),
                 reduction='sum')+.5/C*w[1:].square().sum()
    w,loss=finite_fit(torch.randn(x.size(1),dtype=x.dtype,device=x.device)*.001,objective)
    return (x@w).sigmoid(),dict(weight=w.tolist(),loss=loss)


def weather(d,mode,seed,prepared=None):
    hist=readings(d.xn)
    if mode=='empty':
        wet,fit=sensor_model(d,hist,seed)
        info=dict(mode='empty')
    else:
        f,info=evidence(d,mode) if prepared is None else prepared
        wet,fit=fit_event(d,f,seed)
    spread=torch.stack([wet,(wet-.5).abs()],1)
    return SimpleNamespace(wet=wet,center=hist,spread=spread,
               closed=torch.zeros_like(wet,dtype=torch.bool),info={**info,**fit})
