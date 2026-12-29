"""Label-symmetric majority-vs-rest factorization. No dataset key, example ID, or fallback vote."""
import numpy as np
import torch
import torch.nn.functional as F

H=64
RARITY=0.1
STEPS=64
FIT=dict(C=RARITY,lr=1.,max_iter=160,tolerance_change=1e-11,dtype="float64")
def fit(x,y,k,seed,joint=False):
    """Train on the supplied prefix only. Nonmajority conditional heads share event support."""
    torch.manual_seed(seed)
    classes=torch.arange(k,device=x.device)
    major=torch.bincount(y,minlength=k).argmax()
    idx=torch.cat((classes[classes==major],classes[classes!=major]))
    event=(y!=major)
    target=(y[:,None]==idx[None,:]).long().argmax(1)
    design=torch.cat((x,torch.ones_like(x[:,:1])),1)
    w=(torch.randn(k,design.shape[1],device=x.device,dtype=x.dtype)*.02).requires_grad_()
    opt=torch.optim.LBFGS([w],lr=FIT["lr"],max_iter=FIT["max_iter"],line_search_fn="strong_wolfe",
                          tolerance_change=FIT["tolerance_change"])
    def closure():
        opt.zero_grad()
        logits=design@w.T
        if joint:
            value=F.cross_entropy(logits,target,reduction="sum")
        else:
            value=F.binary_cross_entropy_with_logits(logits[:,0],event.double(),reduction="sum")
            value=value+F.cross_entropy(logits[event,1:],target[event]-1,reduction="sum")
        penalty=w[:,:-1].square().sum()/(2*FIT["C"])
        val=value+penalty
        val.backward()
        return val
    opt.step(closure)
    loss=float(closure().detach())
    assert np.isfinite(loss)
    return w.detach(),idx,loss


def distribution(x,w,order,joint=False):
    logits=x@w[:,:-1].T+w[:,-1]
    if joint:
        p=logits.softmax(1)
    else:
        mass=logits[:,:1].sigmoid()
        p=torch.cat([1-mass,mass*logits[:,1:].softmax(1)],dim=1)
    return p[:,order.argsort()]


def reference(p,ncal,rolling=True):
    """Every query uses past predictions only. For initial calibration rows use the calibration block."""
    assert 0<ncal<len(p)
    idx=torch.arange(len(p),device=p.device)
    ends=idx.clamp_min(ncal) if rolling else idx.new_full(idx.shape,ncal)
    j=torch.arange(min(H,ncal),device=p.device)
    return p[ends[:,None]-1-j[None,:]]


def policy(p,ncal,rolling=True):
    """Estimate the class marginals from a preceding window of soft predictions."""
    ref=reference(p,ncal,rolling)
    pi=ref.mean(1)
    mass=pi.clone()
    hit=ref.square().mean(1)
    for j in range(STEPS):
        z=(pi+mass).clamp_min(1e-9)
        decision=((ref-hit[:,None,:]/z[:,None,:])/z[:,None,:]).argmax(2)
        o=F.one_hot(decision,p.shape[1]).double()
        mass=mass.lerp(o.mean(1),2./(j+2.))
        hit=hit.lerp((ref*o).mean(1),2./(j+2.))
    z=(pi+mass).clamp_min(1e-9)
    return ((p-hit/z)/z).argmax(1)


def support(p,ncal,decisions=None):
    """Detect a class with at least one expected occurrence but no posterior mode."""
    ref=p[:ncal]
    hard=F.one_hot(ref.argmax(1) if decisions is None else decisions[:ncal],p.shape[-1]).sum(0)
    soft=ref.sum(0)
    return (hard==0)&(soft>=1.),hard,soft


def restore(p,ncal,base,posterior,rolling=True,actual=False):
    """Take a partition from raw calibration posteriors, never from downstream labels.
    Compare the missing group's current mass with its recent expected mass.
    Keep within-group evidence separate from the two-group decision.
    """
    missing,_,_=support(p,ncal,base if actual else None)
    ref=reference(posterior,ncal,rolling).mean(1).clamp_min(1.e-9)
    relative=posterior/ref
    lift=((posterior-ref)*missing).sum(1)
    allowed=missing[None,:]==(lift>0)[:,None]
    new=relative.masked_fill(~allowed,-torch.inf).argmax(1)
    # In the covered group retain the original ranking when it is available.
    return torch.where((lift<=0)&~missing[base],base,new)


def split_decision(p,ncal,major):
    """Always split at the training mode, even for binary tasks."""
    ref=reference(p,ncal).mean(1).clamp_min(1.e-9)
    ratio=p/ref
    ratio[:,major]=-torch.inf
    return torch.where(p[:,major]<ref[:,major],ratio.argmax(1),major)
