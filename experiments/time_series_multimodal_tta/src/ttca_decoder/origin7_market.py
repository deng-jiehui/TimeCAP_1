"""Observable market intervals. Reconstruct the foreign close basis before event decoding.

B is the gap between the Tokyo close and the value marked later in New York.
While Tokyo is active, proxy_return - home_return observes B_t - B_{t-1}
with basis noise. Treating this difference as the entire B_t imports a stale
shock with a negative sign. The model conditions on the already known local
move and the later US intraday move. All variance components are train-only.
"""
import math
import numpy as np
import torch
from types import SimpleNamespace


def positive(a):
    return max(float(a),1.e-6)


def lag(x):
    return torch.cat([x[:1],x[:-1]],dim=0)


def market_fields(d):
    j=1 if d.delayed else 0
    # Only the four strictly positive series used below enter a logarithm.
    raw=d.xn[:,:,[0,2,3,7]]
    assert (raw>0).all()
    ret=100*raw.log().diff(dim=1)
    home=ret[:,:,j]
    rms=home.square().mean(1).clamp_min(.0001).sqrt()
    # One-session lag on the closing volatility index to avoid publication timing.
    implied=d.xn[:,-2,1]/math.sqrt(252.)
    scale=(rms*implied).clamp_min(1.e-8).sqrt()
    last=home[:,-1]
    center=[last/scale,home[:,-4:].mean(1)/scale]
    if d.delayed:
        center.extend([ret[:,-1,0]/scale,ret[:,-1,3]/scale,ret[:,-1,2]/scale])
    motion=torch.stack(center,1)
    spread=torch.stack([rms.log(),implied.log(),(home[:,-5:].square().mean(1)+.01).log(),
                        last.abs()/scale],1)
    return last,scale,motion,spread


def readings(d,last):
    assert d.delayed and d.roles==('unhedged','hedged','currency')
    def hedge(x):
        return .5*(x[:,0]+x[:,1]-x[:,2])
    proxy=hedge(100*torch.log1p(d.events[:,1:4]/100))
    within=hedge(d.intraday)
    return proxy-last,within,proxy


def moments(g,l,r,s,active,m):
    # Re-estimate with a linear Gaussian working model in standardized units.
    # Identifying restrictions imply Cov(g_t,r_t)=-Var(B_prev), Cov(g_t,g_prev)
    # =-Var(B_prev), Cov(g_t,l_t)=beta*Var(B_t). Enforce PSD with nonnegative
    # variance components. No outcomes after training are involved.
    idx=torch.where(active[:m]&lag(active)[:m])[0]
    idx=idx[idx>0]
    assert len(idx)>4
    u=g[idx]/s[idx]
    prev=g[idx-1]/s[idx-1]
    late=l[idx]/s[idx]
    move=r[idx]/s[idx-1]
    cov=torch.cov(torch.stack([u,prev,late,move])).cpu().numpy()
    q=positive(min(-.5*(cov[0,1]+cov[0,3]),cov[3,3],.5*cov[0,0]))
    sig=positive(cov[3,3]-q)
    obs=positive(cov[0,0]-2*q)
    coeff=max(0.,min(1.,cov[0,2]/q))
    intr=positive(cov[2,2]-coeff**2*q)
    return dict(q=q,sig=sig,obs=obs,coeff=coeff,intr=intr)


def forward_filter(g,l,r,s,active,params,late=True):
    # Scalar recursion is cheaper on the host. Training, feature construction
    # and all learnable readouts are on the mapped GPU.
    q,sig,obs,beta,intr=[params[k] for k in ('q','sig','obs','coeff','intr')]
    rows=torch.stack([g,l,r,s,active.double()],1).cpu().numpy()
    result=[]
    mu=0.
    prev=rows[0,3]**2
    var=q*prev
    for gap,within,move,scale,opened in rows:
        ref=scale*scale
        if opened:
            # Update yesterday's basis from the now observed Tokyo move.
            gain=var/(var+sig*prev)
            old=mu+gain*(move-mu)
            old_var=(1-gain)*var
            forecast,noise=gap+old,obs*ref+old_var
            carried,carryvar=0.,0.
        else:
            # A local holiday does not realize the old basis; the US move
            # provides an increment and the old state must be carried.
            carried,carryvar=mu,var
            forecast,noise=gap,obs*ref
        gain=q*ref/(q*ref+noise)
        mu,var=gain*forecast,(1-gain)*q*ref
        if late:
            coeff=var*beta/(var*beta**2+intr*ref)
            mu=mu+coeff*(within-beta*mu)
            var=var*(1-coeff*beta)
        mu,var=mu+carried,var+carryvar
        prev=ref
        result.append((mu,math.sqrt(var+sig*ref)))
    pair=g.new_tensor(np.asarray(result))
    assert torch.isfinite(pair).all() and (pair[:,1]>0.).all()
    return pair.unbind(1)


def transform(d,mode='filter'):
    last,scale,center,spread=market_fields(d)
    loc=last*0
    sd=scale
    info={}
    if d.delayed:
        g,l,proxy=readings(d,last)
        valid=lag(d.sessions)>0
        # The first day has no earlier target row. No forward holiday information.
        valid[0]=True
        pars=moments(g,l,last,scale,valid,d.m)
        filtered,uncertainty=forward_filter(g,l,last,scale,valid,pars,late=mode!='no_late')
        if mode in ('filter','no_late'):
            loc,sd=filtered,uncertainty
        elif mode=='gap':
            loc=g
        elif mode=='intraday':
            loc=l
        elif mode=='raw':
            loc=proxy
        elif mode=='stale':
            loc,sd=lag(filtered),lag(uncertainty)
        elif mode!='empty':
            raise KeyError(mode)
        if mode!='empty':
            center=torch.cat([center,(loc/scale)[:,None]],1)
            spread=torch.cat([spread,(loc.abs()/scale)[:,None]],1)
        info=dict(params=pars,projection=mode)
    # Synchronous instruments add no *later* price discovery. Do not inject their
    # direction into the target. Both instruments may use realized/implied risk.
    sd=sd*d.sessions.clamp_min(1).sqrt()
    return SimpleNamespace(loc=loc,sd=sd,center=center,spread=spread,closed=d.sessions==0,info=info)


def weekly(d):
    h=d.xn[:,:,3]
    delta=h.diff(dim=1)
    rms=delta.square().mean(1).clamp_min(.0001).sqrt()
    loc=h[:,-1]-d.boundary
    motion=torch.stack([delta[:,-1]/rms,delta[:,-3:].mean(1)/rms,
                        delta[:,-6:].mean(1)/rms],1)
    spread=torch.stack([rms.log(),delta[:,-4:].square().mean(1).sqrt()/rms],1)
    # The external surveillance report predates this interval. No direct coverage.
    return SimpleNamespace(loc=loc,sd=rms,center=motion,spread=spread,
                           closed=torch.zeros_like(loc,dtype=torch.bool),info={'boundary':d.boundary})
