"""A conditional law for the maximum over a set of standardized threshold queries.

The model sees a vector of observed changes, a history mask and an ordered
matrix of standardized upper limits. It cannot see a task key, class count
embedding, input provider, target date, retrieval memory or target labels.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

WIDTH = 16
MIX = 3
HIDDEN = 48


def increments(x):
    raw = x[:, -WIDTH-1:].diff(dim=-1)
    scale = raw.square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    return raw / scale, scale


def features(h, valid):
    x = h*valid
    v = x[:,-4:]
    # Linear contrasts available to every control and to both signs.
    return torch.cat([x,valid,x.mean(1,True),v.mean(1,True),v.square().mean(1,True),
                      (x[:,1:]*x[:,:-1]).mean(1,True),x.abs().mean(1,True)],1)


def integrate(f, rho):
    """Gumbel copula. rho>=1. Each F has shape [sample, boundary, slot]."""
    h = -f.clamp(1e-8, 1-1e-7).log()
    return (-torch.logsumexp(rho*h.log(),dim=-1,keepdim=True).div(rho).exp()).exp().squeeze(-1)


def distribution(cdf):
    # F(b_1), F(b_2)-F(b_1), ..., 1-F(b_last).
    a = F.pad(cdf,(0,1),value=1.)
    p = torch.diff(F.pad(a,(1,0)),dim=1).clamp_min(1.e-7)
    return p/p.sum(1,True)


class Decoder(nn.Module):
    def __init__(self, mode='law', hidden=HIDDEN):
        super().__init__()
        self.mode = mode
        assert mode in ('law','flat','gaussian','static')
        dim = WIDTH+6
        self.encoder = nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),
                                     nn.Linear(hidden,hidden),nn.SiLU())
        self.head = nn.Linear(hidden, 3*MIX+1 if mode!='gaussian' else 3)
        if mode=='flat':
            # Same history and cutoffs. No shape or factorization constraint.
            self.direct = nn.Sequential(nn.Linear(hidden+5,hidden),nn.SiLU(),nn.Linear(hidden,1))

    def forward(self, h, valid, cuts, pooling='learned'):
        if self.mode=='static':
            valid = torch.zeros_like(valid)
        state = self.encoder(features(h,valid))
        if self.mode=='flat':
            u = cuts.clamp(-12,12)
            inp = torch.cat([F.pad(u.sort(-1).values,(0,4-u.size(-1))),
                             torch.full_like(u[...,:1],math.log(u.size(-1)))],-1)
            a = torch.cat([state[:,None].expand(-1,u.size(1),-1),inp],-1)
            return self.direct(a).squeeze(-1).sigmoid()
        theta = self.head(state)
        rho = (1+F.softplus(theta[:,-1:])).unsqueeze(1)
        c = cuts.unsqueeze(-1)
        if self.mode=='gaussian':
            mean,logsd = theta[:,:-1].chunk(2,-1)
            z = (c-mean[:,None,None,:])*torch.exp(-logsd[:,None,None,:].clamp(-3,3))
            f = torch.special.ndtr(z.squeeze(-1))
        else:
            weight,mean,logsd = theta[:,:-1].chunk(3,-1)
            z = (c-mean[:,None,None,:])*torch.exp(-logsd[:,None,None,:].clamp(-4,3))
            f = (weight.softmax(-1)[:,None,None,:]*z.sigmoid()).sum(-1)
        if pooling=='independent':
            return f.prod(-1)
        if pooling=='nested':
            return f.amin(-1)
        return integrate(f,rho)

    def probabilities(self,h,valid,cuts,pooling='learned'):
        out = self(h,valid,cuts,pooling)
        if self.mode=='flat':
            out = out.sort(dim=1).values
        return distribution(out)


def normal(cuts, rho=2.):
    """Fixed Gaussian marginals and intermediate dependence."""
    return distribution(integrate(torch.special.ndtr(cuts),rho))


def decide(prob, count=64):
    """Macro-F1 policy on past soft forecasts only. Return rows count onward."""
    # Reuse the preregistered decision rule. Its first count outputs are never used.
    p = prob.double()
    ref = p[:-1].unfold(0,count,1).transpose(1,2)
    pi = ref.mean(1)
    mass = pi.clone()
    hit = ref.square().mean(1)
    for it in range(64):
        den = (pi+mass).clamp_min(1e-9)
        pred = ((ref-hit[:,None,:]/den[:,None,:])/den[:,None,:]).argmax(-1)
        vote = (pred[:,:,None] == torch.arange(p.size(1),device=p.device)).double()
        mass = mass.lerp(vote.mean(1),2./(it+2.))
        hit = hit.lerp((ref*vote).mean(1),2./(it+2.))
    den = (pi+mass).clamp_min(1e-9)
    return ((p[count:]-hit/den)/den).argmax(1)
