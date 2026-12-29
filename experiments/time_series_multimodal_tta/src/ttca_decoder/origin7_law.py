"""Learn a conditional density on the rank inside an event reference law.

For an exact training observation use the occupied rank bin. For a censored
class use the fraction of each bin left feasible by the event. This is a
conditional likelihood, not a uniform imputation of outcomes within a class.
"""
from types import SimpleNamespace
import math
import torch
import torch.nn.functional as F

BINS=24
RIDGE=16.
MAXITER=120


def design(a,m,limit=6.):
    tr=a[:m]
    sd=tr.std(0,unbiased=False)
    z=((a-tr.mean(0))/sd.clamp_min(1.e-8)).clamp(-limit,limit)
    return torch.where((sd>1.e-8)[None],z,torch.zeros_like(z))


def ones(x):
    return torch.cat([torch.ones_like(x[:,:1]),x],1)


def finite_fit(w,loss,steps=MAXITER):
    w=w.detach().clone().requires_grad_()
    opt=torch.optim.LBFGS([w],max_iter=steps,line_search_fn='strong_wolfe',
                         tolerance_grad=1.e-8,tolerance_change=1.e-10)
    def closure():
        opt.zero_grad()
        result=loss(w)
        result.backward()
        return result
    opt.step(closure)
    with torch.no_grad():
        val=float(loss(w))
        assert math.isfinite(val) and torch.isfinite(w).all()
        return w.detach(),val


def fractions(cuts,bins=BINS):
    """Bin j may intersect multiple classes. Each column sums to one."""
    edges=torch.cat([torch.zeros_like(cuts[:,:1]),cuts,torch.ones_like(cuts[:,:1])],1)
    grid=torch.arange(bins,device=cuts.device,dtype=cuts.dtype)
    inside=(edges[:,:,None]*bins-grid).clamp(0.,1.)
    fraction=inside.diff(dim=1)
    assert (fraction>=0.).all()
    return fraction


def observed(d,laws,by_class=False):
    if d.actual is None or by_class:
        return laws.a[torch.arange(d.m,device=d.device),d.y]
    # No post-training entry, including no first validation window.
    u=torch.special.ndtr((d.actual-laws.loc[:d.m-1])/laws.sd[:d.m-1])
    pos=(u*BINS).long().clamp(0,BINS-1)
    return F.one_hot(pos,BINS).double()


def reference(d,raw):
    if d.actual is None:
        cuts=1.-raw.wet[:,None]
    else:
        cuts=torch.special.ndtr((d.threshold-raw.loc[:,None])/raw.sd[:,None])
    if d.k==3:
        cuts=torch.where(raw.closed[:,None],cuts.new_tensor([0.,1.]),cuts)
    raw.a=fractions(cuts)
    raw.p=raw.a.mean(-1)
    return raw


def geometry(laws):
    n=laws.a.shape[2]
    t=torch.arange(n,dtype=laws.a.dtype,device=laws.a.device)
    z=torch.special.ndtri((t+.5)/n)
    even=z.square()-z.square().mean()
    # Odd and even coordinates shift the directional and dispersion risks.
    return torch.stack([z/z.std(unbiased=False),even/even.std(unbiased=False)],0)


def train_reference(d,laws,seed,ridge=RIDGE,by_class=False,marginal=False):
    torch.manual_seed(seed)
    feasible=observed(d,laws,by_class)
    m=len(feasible)
    ok=~laws.closed[:m]
    assert (feasible[ok].sum(-1)>0.).all()
    loc=design(laws.center,m)
    scale=design(laws.spread,m)
    if marginal:
        loc=0.*loc
        scale=0.*scale
    a,b=loc.shape[1],scale.shape[1]
    geo=geometry(laws)
    # Global rank mass plus an odd location and an even spread predictor.
    def logits(w,n):
        mu=loc[:n]@w[:a]
        sigma=scale[:n]@w[a:a+b]
        return w[-BINS:]+mu[:,None]*geo[0]+sigma[:,None]*geo[1]
    def objective(w):
        value=logits(w,m)
        ll=(value.softmax(-1)*feasible).sum(-1)
        prior=.5*ridge*w.square().sum()
        return -ll[ok].clamp_min(1.e-25).log().sum()+prior
    initial=torch.randn((a+b+BINS,),dtype=loc.dtype,device=d.device)*.001
    w,loss=finite_fit(initial,objective)
    basis=torch.cat([loc,scale,design(laws.p,m)],1)
    return SimpleNamespace(geo=geo,m=m,obs=feasible,ok=ok,logits=logits(w,d.n),basis=basis,
             info=dict(loss=loss,weights=w.tolist(),ridge=ridge,marginal=marginal,
                       effective=int(ok.sum()),training_count=m,by_class=by_class))


def project_text(text,basis,m,remove=True):
    """Project the same train-fitted linear image out of every query feature.

    Keep the original scale of text. In particular, never rescale a tiny
    residual to unit variance. A linearly redundant text then contributes zero.
    """
    z=text-text[:m].mean(0)
    unit=z[:m].square().sum(1).mean().sqrt().clamp_min(1.e-8)
    t=z/unit
    if remove:
        x=ones(basis)
        w=torch.linalg.pinv(x[:m],rtol=1.e-9)@t[:m]
        t=t-x@w
    # Projection is orthogonal on training rows only. Bound extrapolation leverage.
    return t/t.norm(dim=1,keepdim=True).clamp_min(1.)


def score_weight(z,s,block):
    """Positive part of across-block signal power relative to total power.
    A shrinkage estimate, not a permutation test or a non-harm certificate.
    """
    terms=z[:,:,None]*s[:,None,:]
    sums=F.pad(terms,(0,0,0,0,0,(-len(terms))%block)).reshape(-1,block,z.size(1),s.size(1)).sum(1)
    signal=sums.sum(0).square().sum()
    noise=sums.square().sum()
    return ((signal-noise)/signal.clamp_min(1.e-12)).clamp(0.,1.)


def text_update(text,ref,block,ridge=RIDGE,remove=True,shrink=True):
    """Only evidence for a different conditional rank may change the numerical fit."""
    m=ref.m
    z=project_text(text,ref.basis,m,remove)
    q=ref.logits[:m].softmax(-1)
    post=q*ref.obs
    post=post/post.sum(1,keepdim=True).clamp_min(1.e-25)
    score=(post-q)@ref.geo.T
    score=score*ref.ok[:,None]
    gamma=score_weight(z[:m],score,block) if shrink else z.new_tensor(1.)
    def objective(w):
        x=ref.logits[:m]+(z[:m]@w)@ref.geo
        likelihood=(x.softmax(-1)*ref.obs).sum(1)
        return -likelihood[ref.ok].clamp_min(1.e-25).log().sum()+.5*ridge*w.square().sum()
    w,loss=finite_fit(z.new_zeros((z.size(1),ref.geo.size(0))),objective)
    updated=ref.logits+gamma*((z@w)@ref.geo)
    info=dict(weight=float(gamma),loss=loss,remove=remove,shrink=shrink,
              block=block,residual_power=float(z[:m].square().sum(1).mean()),
              weight_norm=float(w.norm()))
    return updated,info,w


def posterior(laws,logits):
    prob=(laws.a*logits.softmax(-1)[:,None,:]).sum(2)
    assert torch.isfinite(prob).all() and prob.min()>=0
    torch.testing.assert_close(prob.sum(1),torch.ones_like(prob[:,0]),rtol=0,atol=1.e-9)
    return prob


def solve(d,laws,seed,block,*,ridge=RIDGE,by_class=False,marginal=False,
          text=True,remove=True,shrink=True):
    ref=train_reference(d,laws,seed,ridge,by_class,marginal)
    numeric=posterior(laws,ref.logits)
    if text:
        values,record,coef=text_update(d.text,ref,block,ridge,remove,shrink)
    else:
        values,record,coef=ref.logits,{'weight':0.},None
    return SimpleNamespace(p=posterior(laws,values),numeric=numeric,
                scalar=dict(**ref.info,text=record,source=laws.info),text_weights=coef)
