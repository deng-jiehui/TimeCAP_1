"""Recover rolling classifier coefficients without refitting any completed target predictions."""
from frame import *
from stream_base import Density,Engine,coefficients,CONFIG


def coefficients_for(t):
    z=state(t)
    d,*_=inputs(t)
    n=len(d.y)
    warm_n=max(CONFIG.text_dim+1,3*n//5-1)
    recent=np.arange(max(n-64,warm_n+1),n)
    warm=Density(d,warm_n,None,CONFIG).posterior(recent,())
    p=z["p"][:,late(t)]
    return coefficients(Engine(warm,p),p)
