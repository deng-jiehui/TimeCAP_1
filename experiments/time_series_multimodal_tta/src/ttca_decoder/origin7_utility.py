"""One-step macro-F1 under a predictive distribution of unobserved past counts.

Each column is a Bernoulli indicator of a class. Dependence between columns is
allowed. Conditional independence between different target times is the working
model, not a property assumed of sampling errors for the paired time bootstrap.
"""
import torch
import torch.nn.functional as F


def value(known, hits, predicted, p, grid):
    """Expected effect of predicting a positive for each class vs not doing so.

    known[k] is P(previous true count=k), hits[k] is E[TP * 1{count=k}].
    The positive and negative branches below condition on the current label.
    Divide by number of classes for the actual increment in macro F1.
    """
    d=predicted.unsqueeze(-1)+grid
    neg=-(hits/(d*(d+1)).clamp_min(1)).sum(-1)
    pos=((known-hits/(d+1))/(d+2)).sum(-1)
    return (2.0/p.shape[-1])*(p*pos+(1-p)*neg)


def step(known,hits,predicted,p,decision):
    take=F.one_hot(decision,p.size(-1)).to(p)
    q=p.unsqueeze(-1)
    after=known*q
    event=hits*q+after*take.unsqueeze(-1)
    known=known*(1-q)+F.pad(after[...,:-1],(1,0))
    hits=hits*(1-q)+F.pad(event[...,:-1],(1,0))
    return known,hits,predicted+take


@torch.no_grad()
def exact(probabilities, history=None, details=False):
    """Batched causal recurrence, no labels or future probability needed.

    Optional history fixes past decisions for diagnostic calculations. When
    absent, use the previously served decisions. Ties use stable class order.
    """
    n,k=probabilities.shape[-2:]
    assert n>0 and k>=2 and torch.isfinite(probabilities).all()
    assert probabilities.min()>=0. and (probabilities.sum(-1)-1.).abs().max()<1.e-7
    p=probabilities.double()
    shape=p.shape[:-2]+(k,n+1)
    grid=torch.arange(n+1,device=p.device,dtype=p.dtype)
    known=p.new_zeros(shape)
    known[...,0]=1.
    hits=torch.zeros_like(known)
    predicted=torch.zeros_like(known[...,0])
    score=[]
    for t,i in enumerate(p.unbind(-2)):
        gain=value(known,hits,predicted,i,grid)
        decision=gain.argmax(-1) if history is None else history[...,t]
        known,hits,predicted=step(known,hits,predicted,i,decision)
        score.append(gain)
    scores=torch.stack(score,dim=-2)
    if details:
        return scores,known,hits,predicted
    return scores.argmax(-1)


@torch.no_grad()
def mean_counts(p, hard_mean=False):
    """Same access and expanding history, substitute mean counts; optional OMMA gradient."""
    total=torch.zeros_like(p[...,0,:])
    hits=torch.zeros_like(total)
    pred=torch.zeros_like(total)
    actions=[]
    for t,i in enumerate(p.unbind(-2)):
        d=total+pred
        if hard_mean:
            utility=(i-hits/d.clamp_min(1.e-12))/d.clamp_min(1.e-12)
        else:
            neg=-(hits/(d*(d+1.)).clamp_min(1.e-12))
            pos=(1.-hits/(d+1.))/(d+2.)
            utility=i*pos+(1.-i)*neg
        a=utility.argmax(-1)
        o=F.one_hot(a,p.size(-1)).to(p)
        actions.append(a)
        total=total+i
        pred=pred+o
        hits=hits+o*i
    return torch.stack(actions,-1)
