"""Target-clock observation models. Only the training prefix supplies supervision.

The observation interface returns ordered class mass, a physical reference, and
a set of actions certified against uncertainty in the external measurement.
Nothing here chooses a threshold or an evidence weight on held-out targets.
"""
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from interval_law import cdf
from mass_model import fit,distribution
from unify_model import increments

REG=10.0
MAXITER=160
EPS=1.e-7


def standardize(x,ix):
    avg=x[ix].mean(0)
    sd=x[ix].std(0,unbiased=False).clamp_min(1.e-6)
    return ((x-avg)/sd).clamp(-6,6)


def normalize(p):
    v=p.clamp_min(EPS)
    return v/v.sum(-1,True)


def binary(p):
    return normalize(torch.stack([1.-p,p],-1))


def optimize(size,dev,objective,seed):
    torch.manual_seed(seed)
    w=(.01*torch.randn(size,dtype=torch.float64,device=dev)).requires_grad_()
    opt=torch.optim.LBFGS([w],lr=1.,line_search_fn='strong_wolfe',max_iter=MAXITER,tolerance_change=1.e-10)
    def call():
        opt.zero_grad()
        loss=objective(w)
        loss.backward()
        return loss
    opt.step(call)
    loss=float(call().detach())
    assert np.isfinite(loss) and torch.isfinite(w).all()
    return w.detach(),loss


def flat(features,tr,y,k,seed):
    """Same inputs, conventional multiclass logistic regression."""
    x=standardize(features,tr)
    w,order,loss=fit(x[tr],y,k,seed,joint=True)
    return distribution(x,w,order,True),dict(weights=w.tolist(),order=order.tolist(),loss=loss)


def readings(x):
    humidity,pressure,temp,speed,direction=x.unbind(-1)
    # Only the last observed day. Absolute temperature separates snow from rain.
    return torch.stack([humidity[:,-1],humidity[:,-6:].mean(1),humidity.mean(1),
        pressure[:,-1],pressure[:,-1]-pressure[:,-6],pressure[:,-1]-pressure[:,0],
        temp[:,-1],(273.15-temp[:,-1]).relu(),temp[:,-1]-temp[:,-6],
        speed[:,-6:].mean(1)],1)


def slots_model(slots):
    """Contingent union bounds if slot and target events coincide. No cross-target claim."""
    p=slots.clamp(.005,.995)
    lo=p.amax(1)
    hi=p.sum(1).clamp_max(1.)
    independent=1-(1-p).prod(1)
    assert (lo<=independent+1e-12).all() and (independent<=hi+1e-12).all()
    return independent,lo,hi


def weather(x,tr,y,seed,p=None,mode='conditional'):
    """Offset Bernoulli model in target space. The reference has no transferred copula."""
    hist=readings(x)
    empty=x.new_zeros(len(x))
    if p is None:
        ref=empty+.5
        low,high=empty,empty+1.
        features=hist
    else:
        ref,low,high=slots_model(p)
        features=torch.cat([p,hist],1)
    if mode=='flat':
        pred,state=flat(features,tr,y,2,seed)
    else:
        eta=torch.logit(ref,eps=EPS)
        if p is None:
            z=hist
        else:
            # The log-odds correction is conditional on overlap, lead and measured history.
            shape=torch.stack([eta,low,ref-low,high-ref,p[:,-1]-p[:,0]],1)
            z=shape if mode=='only_slots' else torch.cat((shape,hist),1)
        if mode=='offset':
            z=z[:,:1]
        z=standardize(z,tr)
        def objective(w):
            logits=eta[tr]+z[tr]@w[:-1]+w[-1]
            return F.binary_cross_entropy_with_logits(logits,y.double(),reduction='sum')+REG*.5*w[:-1].square().sum()
        w,loss=optimize(z.size(1)+1,x.device,objective,seed)
        pred=binary((eta+z@w[:-1]+w[-1]).sigmoid())
        state=dict(weights=w.tolist(),loss=loss)
    certain=torch.where(low>.5,1,torch.where(high<.5,0,-1))
    return SimpleNamespace(p=pred,reference=binary(ref),bounds=(low,high),certain=certain,state=state,
                           features=features)


def lags(a,n):
    """At index t the most recent entry is t itself. No circular wrap-around."""
    return torch.stack([a if i==0 else F.pad(a[:-i],(i,0)) for i in range(n)],1)


def money(d,x,e,mode):
    delayed=d.ds.endswith('nikkei')
    j=2 if delayed else 0
    level=100*x[:,:,j].log()
    hist,rms=increments(level)
    implied=x[:,-2,1]/np.sqrt(252.)
    scale=(rms[:,0]*implied).clamp_min(1.e-6).sqrt()
    ret=100*x.log().diff(dim=1)
    lag=ret[:,-1,j]
    recent=ret[:,-5:,j].square().mean(1).sqrt()
    target=level[:len(d.tr),-1].diff()
    t=100*torch.log1p(x.new_tensor([-.01,.01]))
    limits=t.expand(len(x),2)
    vix=ret[:,-2,1]  # preserve a full-session lag
    # All these returns are observed at the end of the historical input window.
    market=ret[:,-1,0]
    yen=ret[:,-1,7]
    center=lag*0
    direction=[lag/scale,hist[:,-4:].mean(1),vix]
    if delayed:
        direction.extend([market/scale,yen/scale,ret[:,-1,3]/scale])
    dispersion=[scale.log(),(implied/rms[:,0]).log(),(recent+.05).log(),lag.abs()/scale]
    if e is not None:
        if delayed:
            center=100*torch.log1p(e[:,0]/100)
            # The quotient of successive close-to-close returns is a difference of gaps.
            # Lagged differences allow recovery of the prior market-close basis.
            if mode!='instant':
                gaps=lags(center,5)
                direction.extend([gaps[:,1]/scale,gaps[:,2:].mean(1)/scale])
            direction.extend([center/scale,(e[:,1]-e[:,3]-e[:,2])/scale])
            dispersion.extend([center.abs()/scale,(e[:,1]-e[:,3]-e[:,2]).abs()/scale])
        else:
            relative=e[:,1+(e.shape[1]-1)//2:]
            dispersion.extend([relative.square().mean(1).sqrt()/scale,relative.abs().amax(1)/scale])
            if mode=='open':
                direction.extend(relative.T/scale)
    return target,limits,center,scale,torch.stack(direction,1),torch.stack(dispersion,1)


def weekly(d,x,e,mode):
    level=x[:,:,3]
    boundary=7.84 if d.ds.endswith('mortality') else 6.26
    z,rms=increments(level)
    gap=level[:,-1]-boundary
    scale=rms[:,0].clamp_min(.01)
    target=level[:len(d.tr),-1].diff()
    # A one-week change must exceed the residual distance to the published threshold.
    limits=-gap[:,None]
    location=[z[:,-1],z[:,-3:].mean(1),z[:,-6:].mean(1)]
    dispersion=[scale.log(),z[:,-4:].square().mean(1).sqrt()]
    if e is not None:
        delta=e[:,:4].diff(dim=1)
        dispersion.append(delta.square().mean(1).sqrt())
        if mode=='open':
            location.extend(delta.T)
    return target,limits,0*gap,scale,torch.stack(location,1),torch.stack(dispersion,1)


def ordered(limits,mu,sd):
    f=cdf((limits-mu[:,None])/sd[:,None])
    return normalize(F.pad(f,(1,1),value=0.).diff(dim=1)+F.pad(torch.ones_like(f[:,:1]),(f.size(1),0)))


def step(d,x,tr,y,seed,e=None,mode='conditional'):
    """Student t5 conditional change likelihood. Two adjacent training windows per label."""
    assert torch.equal(tr,torch.arange(len(tr),device=x.device))
    interface=money if d.group=='finance' else weekly
    target,limits,center,scale,loc,vol=interface(d,x,e,mode)
    idx=tr[:-1]
    # Do not use a single post-training window even for the final training change.
    assert idx[-1]+1==tr[-1] and torch.isfinite(target[idx]).all()
    encoded=(target[idx,None]>limits[idx]).sum(1)
    assert torch.equal(encoded,y[:-1]),(d.ds,torch.where(encoded!=y[:-1]))
    features=torch.cat([limits/scale[:,None],center[:,None]/scale[:,None],loc,vol],1)
    if mode=='flat':
        pred,state=flat(features,tr,y,d.k,seed)
    elif mode=='physical':
        pred=ordered(limits,center,scale*np.sqrt(.6))
        state={}
    else:
        a,b=standardize(loc,idx),standardize(vol,idx)
        size=a.size(1)+b.size(1)+2
        cut=a.size(1)
        def params(w,rows):
            delta=a[rows]@w[:cut]+w[cut]
            ratio=b[rows]@w[cut+1:-1]+w[-1]
            return center[rows]+scale[rows]*delta,scale[rows]*ratio.clamp(-3,3).exp()
        def objective(w):
            mu,sd=params(w,idx)
            z=(target[idx]-mu)/sd
            penalty=(w[:cut].square().sum()+w[cut+1:-1].square().sum())*REG*.5
            return (sd.log()+3*torch.log1p(z.square()/5)).sum()+penalty
        w,loss=optimize(size,x.device,objective,seed)
        mu,sd=params(w,slice(None))
        pred=ordered(limits,mu,sd)
        state=dict(weights=w.tolist(),loss=loss)
    reference=ordered(limits,center,scale*np.sqrt(.6))
    # A single proxy does not imply a distribution-free inequality. Never assert certification.
    certain=torch.full_like(center,-1,dtype=torch.long)
    return SimpleNamespace(p=pred,reference=reference,bounds=None,certain=certain,
                           state=state,features=features)
