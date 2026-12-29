"""One conditional distribution for any field subset, label alphabet or issuing agency.

The predictor can't read a dataset name. A fixed estimator consumes an in-context
support set, the query history, up to two retrieved fields and ordered event cuts.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import stdtr, softmax
from memory import Channel, Settings


@dataclass(frozen=True)
class Rules(Settings):
    df: int=5
    replicates: int=4       # average of 4 normalized exponential weights per observation
    cap: float=4.          # robustness limit in support standard deviations


def dynamic(x):
    """Dimensionless velocities, normalized over this one input sequence only."""
    diff=np.diff(x,axis=1)
    rms=np.sqrt(np.mean(diff**2,axis=1,keepdims=True))
    speed=diff/np.maximum(rms,1.e-10)
    return np.hstack([speed[:,-1],speed[:,-2],speed[:,-4:].mean(1),speed[:,-8:].mean(1),
                      speed.mean(1),speed[:,-4:].std(1),speed[:,-1]-speed[:,-2]])


def expanded(a,cuts):
    # A moving interval width measures the local scale for ordered-event targets.
    # For an isolated boundary there is no width and no redundant copy to append.
    if cuts.shape[1]==1:
        return a
    width=np.diff(cuts,axis=1).mean(1)
    assert np.all(width>0)
    return np.hstack([a, a*width[:,None]])


class Fields(Channel):
    """Estimate usable channel energy relative to support sampling noise."""
    def __init__(self,a,m,target,w,rank=None):
        super().__init__(a,m,target,w,rank)
        # Attenuate weak channels: squared correlation versus the noise maximum
        # for d columns. No decision threshold or target-specific coefficient.
        v=self.support/self.scale
        cov=(w*target)@v/m
        corr2=cov**2/(np.average(target**2,weights=w)+1e-8)
        peak=corr2.max()
        mass=peak/(peak+2*np.log1p(v.shape[1])*(w@w)/(m*m))
        self.support*=np.sqrt(mass)
        self.scale*=np.sqrt(mass)


class Density:
    def __init__(self,d,m,seed,cfg):
        self.cfg=cfg
        self.cuts=d.cuts
        self.m=m
        self.cache={}
        self.y=d.target[:m]
        assert m<=len(d.y) and len(self.y)==m
        w=np.ones(m) if seed is None else np.random.default_rng(seed).exponential(size=(cfg.replicates,m)).mean(0)
        self.w=w/w.mean()
        center=np.average(self.y,weights=w)
        spread=np.sqrt(np.average((self.y-center)**2,weights=w)).clip(1.e-7)
        v=center+(self.y-center).clip(-cfg.cap*spread,cfg.cap*spread)
        self.offset=np.average(v,weights=w)
        self.target=v-self.offset
        def field(a,rank=None):
            return Fields(a,m,self.target,self.w,rank)
        self.history=field(d.h)
        self.velocity=field(dynamic(d.x))
        self.text=field(d.words,cfg.text_dim)
        # Estimate support statistics here. No query tool may be indexed until open().
        self.tools=[Deferred(a,d.cuts,m,self.target,self.w) for a in d.tools]

    def fit(self,mask,text=True):
        key=(tuple(sorted(mask)),text)
        if key not in self.cache:
            fields=[self.history,self.velocity]+[self.text]*int(text)+[self.tools[j] for j in key[0]]
            x=np.hstack([f.support for f in fields])
            lam=self.cfg.precision
            gram=(x.T*self.w)@x
            eye=np.eye(gram.shape[0])
            def fit(y,strength):
                return cho_solve(cho_factor(gram+strength*eye),x.T@(self.w*y))
            loc=fit(self.target,lam)
            err=self.target-x@loc
            noise=np.sqrt(np.average(err**2,weights=self.w)+lam*(loc@loc)/self.m).clip(1.e-6)
            # First-order regression of absolute deviations. Condition local dispersion
            # on the same acquired fields, with the same prior precision.
            deviation=np.abs(err)
            amplitude=np.average(deviation,weights=self.w).clip(1.e-6)
            scatter=fit(deviation/amplitude-1,lam)
            self.cache[key]=(fields,loc,noise,scatter)
        return self.cache[key]

    def posterior(self,rows,mask=(),text=True):
        assert len(set(mask))==len(mask)
        fields,beta,noise,scatter=self.fit(mask,text)
        x=np.hstack([f.open(rows) for f in fields])
        loc=self.offset+x@beta
        nu=self.cfg.df
        # A smooth positive scale, with unit derivative at zero. Student residuals
        # are standardized to unit variance before applying the recorded event cuts.
        sd=noise*np.sqrt((nu-2)/nu)*np.exp(np.tanh(x@scatter))
        cdf=stdtr(nu,(self.cuts[rows]-loc[:,None])/sd[:,None])
        p=np.diff(cdf,axis=1,prepend=0.,append=1.)
        assert np.isfinite(p).all() and (p>=0).all()
        return p

    def issue(self,rows,plans,text=True):
        assert len(rows)==len(plans)
        p=np.empty((len(rows),self.cuts.shape[1]+1))
        index={}
        for i,mask in enumerate(plans):
            index.setdefault(tuple(sorted(mask)),[]).append(i)
        for mask,ix in index.items():
            p[ix]=self.posterior(rows[ix],mask,text)
        return p

    def snapshot(self,file):
        payload={}
        for (mask,text),(_,location,noise,scatter) in self.cache.items():
            key='_'.join(['fit',str(int(text)),*map(str,mask)])
            payload[key]=np.r_[noise,location,scatter]
        with file.open('xb') as f:
            np.savez_compressed(f,w=self.w,offset=self.offset,**payload)


class Deferred:
    """Keep public exposure separate from a paid row of the tool table."""
    def __init__(self,raw,cuts,m,target,w):
        self.raw,self.cuts=raw,cuts
        self.model=Fields(expanded(raw[:m],cuts[:m]),m,target,w)
        self.support=self.model.support

    def open(self,rows):
        a=expanded(self.raw[rows],self.cuts[rows])
        return self.model.normalize(a)*self.model.scale


def loss(truth,p):
    return ((truth-p)**2).sum(1)


class Quotes:
    """Pre-posterior value of the next read, using prior chronological interventions."""
    def __init__(self,d,cfg):
        split=3*d.m//5
        self.rows=rows=np.arange(split,4*d.m//5)
        self.cfg=cfg
        self.live=Density(d,d.m,None,cfg)
        n=len(d.names)
        model=Density(d,split,None,cfg)
        truth=np.eye(d.k)[d.y[rows]]
        self.past={}
        self.prices={}
        for a in [()]+[(j,) for j in range(n)]:
            before=model.posterior(rows,a)
            gain=np.zeros((len(rows),n))
            for j in range(n):
                if j not in a:
                    after=model.posterior(rows,a+(j,))
                    gain[:,j]=loss(truth,before)-loss(truth,after)
            self.past[a]=(self.state(model,rows,a,before),gain)
            self.prices[a]=gain.mean(0)
        self.fixed=[]
        for i in range(cfg.budget):
            g=self.prices[tuple(self.fixed)].copy()
            g[self.fixed]=-np.inf
            self.fixed.append(int(g.argmax()))

    @staticmethod
    def state(model,rows,seen,p):
        # Conditional on *what* was actually returned, not just the first tool ID.
        return [p,model.history.open(rows),model.velocity.open(rows)]+[
                    model.tools[j].open(rows) for j in seen]

    def quote(self,rows,seen=()):
        p=self.live.posterior(rows,seen)
        past,gain=self.past[seen]
        now=self.state(self.live,rows,seen,p)
        distance=np.zeros((len(rows),len(gain)))
        for a,b in zip(now,past):
            num=((a[:,None]-b[None])**2).sum(2)
            distance+=num/max(2*b.var(0).sum(),1.e-7)
        w=softmax(-distance,axis=1)
        local=w@gain
        # Weighted standard error of the counterfactual gain.
        se=np.sqrt(np.sum(w[:,:,None]**2*(gain[None]-local[:,None])**2,axis=1)+1e-12)
        return p,local,se


def combine(q,r):
    """One soft report in a symmetric Dirichlet(1) channel. Likelihood ratio <=2."""
    a=q*(1+r)
    return a/a.sum(1,keepdims=True)
