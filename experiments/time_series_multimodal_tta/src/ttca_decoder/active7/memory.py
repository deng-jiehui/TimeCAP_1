"""Shared kernel model. One posterior for an arbitrary set of channels and ordered cuts.
There is no task key, domain classifier, gate table or per-dataset neural head.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import ndtr,softmax
from scipy.linalg import cho_factor,cho_solve,eigh


@dataclass(frozen=True)
class Settings:
    text_dim:int=8
    precision:float=10.   # fixed prior C=0.1
    history:int=64
    worlds:int=512
    alpha:float=.30
    budget:int=2
    price:float=0.       # hard budget. Stop if there is no estimated gain.


class Channel:
    """Project a field using support rows only. Missing values yield zero standardized evidence."""
    def __init__(self,raw,m,target,weight,rank=None):
        self.raw=raw
        x=raw[:m].astype(float)
        self.basis=None
        if rank:
            self.origin=x.mean(0)
            a=x-self.origin
            # Fit PCA in example space, never center on future queries.
            val,u=eigh(a@a.T,subset_by_index=(m-rank,m-1))
            self.basis=a.T@u/np.sqrt(val.clip(1e-10))
            x=a@self.basis
        valid=np.isfinite(x)
        count=valid.sum(0).clip(1)
        self.mean=np.where(valid,x,0.).sum(0)/count
        self.std=np.sqrt((np.where(valid,x-self.mean,0.)**2).sum(0)/count)
        self.std=np.where(self.std>1e-7,self.std,np.inf)
        a=self.normalize(x)
        # Rank one supervised feature attention, corrected for finite memory size.
        cov=(target*weight)@a/m
        corr=cov/np.sqrt(np.average(target**2,weights=weight)+1e-8)
        rel=np.maximum(0,corr**2-1/m)
        self.scale=np.sqrt((rel+1/(m*a.shape[1]))/(rel.sum()+1/m))
        self.support=a*self.scale

    def normalize(self,x):
        return np.nan_to_num((x-self.mean)/self.std).clip(-5.,5.)

    def open(self,rows):
        x=self.raw[rows]
        if self.basis is not None:x=(x-self.origin)@self.basis
        return self.normalize(x)*self.scale


class Memory:
    """Linear kernel attention over a chronological support set with a Gaussian likelihood.
    The posterior for any tool subset is fitted on demand using only the same training prefix.
    """
    def __init__(self,d,m,seed,settings):
        self.m=m; self.cfg=settings
        self.cuts=d.cuts
        self.seed=seed
        self.w=np.ones(m) if seed is None else np.random.default_rng(seed).exponential(size=m)
        self.w/=self.w.mean()
        self.offset=np.average(d.target[:m],weights=self.w)
        self.target=d.target[:m]-self.offset
        def channel(a,rank=None):return Channel(a,m,self.target,self.w,rank)
        self.history=channel(d.h)
        self.text=channel(d.words,settings.text_dim)
        self.tools=[channel(a) for a in d.tools]
        self.cache={}

    def fit(self,mask,text=True):
        key=(tuple(sorted(mask)),text)
        if key not in self.cache:
            fields=[self.history]+[self.text]*int(text)+[self.tools[j] for j in key[0]]
            a=np.hstack([f.support for f in fields])
            prior=np.eye(a.shape[1])*self.cfg.precision
            mat=cho_factor((a.T*self.w)@a+prior)
            # Linear attention: solve the support covariance once, query only reads selected keys.
            beta=cho_solve(mat,a.T@(self.w*self.target))
            noise=np.sqrt(max(1e-7,np.average(self.target*(self.target-a@beta),weights=self.w)))
            self.cache[key]=(fields,beta,noise)
        return self.cache[key]

    def posterior(self,rows,mask=(),text=True):
        assert len(set(mask))==len(mask)
        fields,beta,noise=self.fit(mask,text)
        x=np.hstack([field.open(rows) for field in fields])
        loc=self.offset+x@beta
        cdf=ndtr((self.cuts[rows]-loc[:,None])/noise)
        prob=np.diff(cdf,axis=1,prepend=0.,append=1.)
        assert (prob>=0).all() and np.isfinite(prob).all()
        return prob

    def issue(self,rows,plans,text=True):
        out=np.zeros((len(rows),self.cuts.shape[1]+1))
        assert len(plans)==len(rows)
        for mask in sorted(set(plans)):
            ix=np.array([i for i,a in enumerate(plans) if a==mask])
            out[ix]=self.posterior(rows[ix],mask,text)
        return out

    def snapshot(self,file):
        with file.open('xb') as h:
            np.savez_compressed(h,weight=self.w,offset=self.offset,target=self.target,
                **{('b_'+str(int(text))+'_'+''.join(map(str,mask))):np.r_[noise,beta]
                   for (mask,text),(_,beta,noise) in self.cache.items()})


class Value:
    """Estimate gain before reading a tool, from an earlier 60/20/20 shadow experiment.
    A row only conditions on numeric history, the free posterior and already revealed evidence.
    """
    def __init__(self,d,settings):
        m=3*d.m//5
        self.rows=rows=np.arange(m,4*d.m//5)
        self.cfg=settings
        self.live=Memory(d,d.m,None,settings)
        old=Memory(d,m,None,settings)
        self.n=len(d.names)
        self.past={}
        # The records used for counterfactual acquisition costs come only from the inner middle fifth.
        truth=np.eye(d.k)[d.y[rows]]
        self.feature=old.history.support
        self.h=old.history.open(rows)
        for a in [()]+[(j,) for j in range(self.n)]:
            p=old.posterior(rows,a)
            before=((truth-p)**2).sum(1)
            gain=np.zeros((len(rows),self.n))
            for j in range(self.n):
                if j not in a:
                    after=old.posterior(rows,a+(j,))
                    gain[:,j]=before-((truth-after)**2).sum(1)
            self.past[a]=(p,gain)
        self.fixed=[]
        for i in range(settings.budget):
            g=self.past[tuple(self.fixed)][1].mean(0)
            g[self.fixed]=-np.inf
            self.fixed.append(int(g.argmax()))

    def quote(self,rows,seen=()):
        p=self.live.posterior(rows,seen)
        prior,gain=self.past[seen]
        # Adaptive bandwidth from the earlier memory. Weight in both history and posterior space.
        def distance(x,y):
            delta=((x[:,None]-y[None])**2).sum(2)
            scale=np.maximum(1e-7,2*y.var(0).sum())
            return delta/scale
        h=self.live.history.open(rows)
        dist=distance(p,prior)+distance(h,self.h)
        weights=softmax(-dist,axis=1)
        local=weights@gain
        se=np.sqrt((weights**2)@((gain-gain.mean(0))**2)+1e-12)
        return p,local,se
