"""Convert physical units to a threshold query. No fitted transforms or labels."""
from typing import NamedTuple
import numpy as np
import torch
from unify_model import increments, WIDTH


class Query(NamedTuple):
    h: torch.Tensor
    mask: torch.Tensor
    cuts: torch.Tensor

    def slice(self, ix):
        return Query(*(x[ix] for x in self))


def physical(history, boundaries, center, scale):
    """All observations refer to the same underlying event, in sensor units."""
    assert center.ndim==scale.ndim==boundaries.ndim==2 and center.shape==scale.shape
    assert (scale>0).all() and (boundaries[:,1:] > boundaries[:,:-1]).all()
    cuts = (boundaries.unsqueeze(-1)-center.unsqueeze(1))/scale.unsqueeze(1)
    mask = torch.ones_like(center[:,:1])
    if history is None:
        h = mask.new_zeros(len(mask),WIDTH)
        mask = mask*0
    else:
        h,_ = increments(history)
    return Query(h, mask, cuts)


def query(d,device):
    def t(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    x = t(d.x)
    if x.ndim==2:
        # Independent ordinal benchmark. Thresholds are set by the past, in raw units.
        _,s = increments(x)
        b = t([-.5,.5]).expand(len(x),-1)
        return physical(x,b,torch.zeros_like(s),torch.ones_like(s))
    if d.group=='weather':
        # Latest issued six-hour probabilities, mapped to unit normal offsets.
        # Read only date-checked slots. No weather ground truth history is assumed.
        from unify_data import ASOF,gd
        key = 'encoded/'+d.ds+'.npz'
        assert gd.sha(ASOF/key)==gd.read(ASOF/'lock.json')['files'][key]
        with np.load(ASOF/key,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['ids'],d.ids)
            np.testing.assert_array_equal(z['dates'],d.dates)
            slots = z['slots']
        control = np.where(d.ok[:,1],d.events[:,3],d.events[:,0])
        np.testing.assert_allclose(100*slots[:,:,1].max(1),control,atol=1.e-6)
        p = t(slots[:,:,1]).clamp(.005,.995)
        valid = t(slots[:,:,6])>0
        m = torch.where(valid,torch.special.ndtri(p),torch.full_like(p,-8.))
        # For a completely unavailable report submit one neutral query.
        m[~valid.any(1),0] = 0.
        return physical(None,0*m[:,:1],m,torch.ones_like(p))
    if d.group=='healthcare':
        x = x[:,:,3]
        _,s = increments(x)
        b = torch.full_like(s,{'healthcare_positive':6.26,'healthcare_mortality':7.84}[d.ds])
        return physical(x,b,x[:,[-1]],s)
    assert d.group=='finance'
    col = 2 if d.ds.endswith('_nikkei') else 0
    # Same interface for both markets. A synchronous proxy contributes zero
    # measured move. VIX is only used at a full session lag.
    level = 100*torch.log(x[:,:,col]/x[:,[-1],col])
    _,rms = increments(level)
    implied = x[:,[-2],1]/np.sqrt(252.)
    n = t(d.sessions)[:,None]
    scale = (rms*implied*n).clamp_min(1.e-8).sqrt()
    move = 100*torch.log1p(t(d.pivot)[:,None]/100)
    b = (100*torch.log1p(t([-.01,.01]))).expand(len(level),-1)
    return physical(level,b,move*(n>0),scale)
