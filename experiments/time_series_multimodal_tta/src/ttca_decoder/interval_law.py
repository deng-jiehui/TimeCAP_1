"""Ordered forecast, then exact integration of censored historical ranks. No test labels."""
import numpy as np
import torch
from torch.nn.functional import one_hot
from bias_calendar import tokyo_sessions
from mass_model import fit,distribution,policy


def inputs(d,s):
    if d.group=='finance':
        jp=d.ds.endswith('nikkei')
        r=100*np.diff(np.log(d.x[:,:,[2 if jp else 0,0]].astype(float)),axis=1)
        h=r[:,:,0]
        sessions=tokyo_sessions(s.cut,d.dates) if jp else np.ones(len(r))
        if s.events.shape[1]:
            assert (s.issued<=s.cut[:,None]).all() and (s.cut<d.dates).all()
        # Distinguish new observations after the target market closed from synchronous ones.
        loc=np.c_[s.p,r[:,-1,1],-s.events[:,3]] if jp else h[:,[-1]]
        vol=np.c_[np.log(d.x[:,-2,1]),np.log(h.std(1)+.01),np.log(h[:,-5:].std(1)+.01),np.abs(h[:,-1])]
        return loc,vol,sessions
    if d.group=='healthcare':
        h=d.x[:,:,3]
        return np.c_[s.p,h[:,-1]-h[:,-2],h[:,-1]-h[:,-4]],np.log(.01+np.diff(h,axis=1).std(1))[:,None],np.ones(len(h))
    return np.c_[s.events,s.ok,d.compact],np.zeros((len(d.x),0)),np.ones(len(d.x))


def cdf(x):
    a=torch.atan(x/np.sqrt(5))
    return .5+(a+2/3*torch.sin(2*a)+torch.sin(4*a)/12)/torch.pi


def anchor(x,v,n,y,k,seed,binary=False,constant=False,censored=False):
    torch.manual_seed(seed)
    w=(.02*torch.randn(x.size(1)+v.size(1)+2,dtype=x.dtype,device=x.device)).requires_grad_()
    opt=torch.optim.LBFGS([w],max_iter=160,line_search_fn='strong_wolfe',tolerance_change=1e-10)
    a=x.size(1)
    def forward(m):
        loc=x[:m]@w[:a]+w[a]
        scale=torch.exp((w[-1]+v[:m]@w[a+1:-1]*(not constant)).clamp(-6,6))*n[:m].clamp_min(1).sqrt()
        if binary:
            p=loc.sigmoid()
            return torch.stack([1-p,p],1),loc,scale
        if k==3:
            l,h=cdf((-1-loc)/scale),cdf((loc-1)/scale)
            p=torch.stack([l,1-l-h,h],1)
            p=torch.where((n[:m]==0)[:,None],x.new_tensor([0.,1.,0.]),p)
        else:
            h=cdf(loc/scale)
            p=torch.stack([1-h,h],1)
        return p,loc,scale
    def closure():
        opt.zero_grad()
        p,mu,sd=forward(len(y))
        loss=(-(p.gather(1,y.long()[:,None]).clamp_min(1e-12)).log().sum() if binary or censored else
              (sd.log()+3*torch.log1p(((y-mu)/sd).square()/5))[n[:len(y)]>0].sum())
        obj=loss+2.5*(w[:a].square().sum()+w[a+1:-1].square().sum())
        obj.backward()
        return obj
    opt.step(closure)
    with torch.no_grad():
        p,mu,sd=forward(len(x))
        assert torch.isfinite(p).all()
        return p.clamp_min(0),mu,sd,w.detach()


def interval(p):
    hi=torch.stack([p[...,:j+1].sum(-1) for j in range(p.shape[-1])],-1)
    return hi-p,hi


def move(src,y,dst):
    lo,hi=interval(src)
    l,h=interval(dst)
    select=lambda z:z.gather(-1,y[...,None])
    a,b=select(lo),select(hi)
    overlap=(torch.minimum(b,h[:,None])-torch.maximum(a,l[:,None])).clamp_min(0)
    return overlap/(b-a).clamp_min(1e-14)


def run(d,s,device,seed):
    def t(x,dt=torch.double):return torch.as_tensor(x,dtype=dt,device=device)
    m=len(d.tr); a=m*4//5
    assert np.array_equal(d.tr,np.arange(m)) and np.array_equal(d.q,np.arange(m,len(d.x)))
    assert max(d.dates[:a])<min(d.dates[a:m]) or d.ds.endswith('mortality')
    loc,vol,n=inputs(d,s)
    def z(v):
        return t(((v-v[:a].mean(0))/np.maximum(1e-6,v[:a].std(0))).clip(-8,8))
    x,v,n=z(loc),z(vol),t(n)
    k=d.k; y=t(d.train_y,torch.long); target=t(d.actual); binary=d.group=='weather'
    features=torch.cat([x,v,n[:,None]],1)
    q=t(d.q,torch.long); mem=torch.arange(a,m,device=device)[n[a:m]>0]
    nc=len(d.val)//2
    p,mu,sd,w=anchor(x,v,n,target[:a],k,seed,binary)
    full,_,_,wf=anchor(x,v,n,target,k,seed,binary)
    const,_,_,wc=anchor(x,v,n,target[:a],k,seed,binary,True)
    ordinal,_,_,wo=anchor(x,v,n,y,k,seed,binary,censored=True)
    static,_,_,ws=anchor(x,v,n,target,k,seed,binary,True)
    single,_,_,wu=anchor(x,v[:,:1],n,target,k,seed,binary)
    same,order,_=fit(features[:m],y,k,seed,True)
    direct=distribution(features[q],same,order,True)
    # The same label-free neighbors are used for all methods. No calendar lookahead.
    idx=torch.cdist(features[q],features[mem]).topk(min(32,len(mem)),largest=False).indices
    ix=mem[idx]; prior=p[q]
    moved=move(p[ix],y[ix],prior)
    raw=one_hot(y[ix],k).double()
    def local(votes):return (votes.mean(1)+prior)/2
    pool=torch.cat([move(p[mem][None].expand(len(chunk),-1,-1),y[mem][None].expand(len(chunk),-1),chunk).mean(1)
                    for chunk in prior.split(128)])
    shuffled=mem[torch.randperm(len(mem),device=device)][idx]
    prob=dict(ordinal=ordinal[q],static=static[q],scalar=single[q],rank=local(moved),raw=local(raw),anchor=prior,full=full[q],constant=const[q],direct=direct,
              pool=(prior+pool)/2,shuffle=local(move(p[shuffled],y[shuffled],prior)),knn=raw.mean(1))
    if not binary:
        innovation=(target[ix]-mu[ix])/sd[ix]
        yy=mu[q,None]+sd[q,None]*innovation
        classes=(yy>0).long() if k==2 else (yy>=-1).long()+(yy>=1).long()
        prob['exact']=local(one_hot(classes,k).double())
    else:prob['exact']=prob['rank']
    if (n[q]==0).any():
        for arm in prob:prob[arm]=torch.where((n[q]==0)[:,None],prior,prob[arm])
    for val in prob.values():torch.testing.assert_close(val.sum(1),torch.ones_like(val[:,0]),atol=1e-7,rtol=0)
    pred={arm:policy(val,nc) for arm,val in prob.items()}
    pred.update(maximum=prior.argmax(1),fixed=policy(prior,nc,False),rank_max=prob['rank'].argmax(1),direct_max=direct.argmax(1))
    return pred,prob,dict(ordinal=wo,static=ws,scalar=wu,prefix=w,full=wf,constant=wc,direct=same,order=order,idx=ix)
