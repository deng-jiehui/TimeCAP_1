"""Forecast distribution with modular evidence channels and protected updates.

fit_channels only sees training targets. serve() also runs on a growing prefix
and requires neither training nor query labels. No task key in the decision rule.
"""
import numpy as np
import torch
from torch.nn import functional as F
from mass_model import fit, distribution, policy
from interval_law import anchor, cdf
from case_memory import distance, read


def z(a,m):
    return ((a-a[:m].mean(0))/a[:m].std(0,unbiased=False).clamp_min(1e-6)).clamp(-8,8)


def binary(p):
    return torch.stack([1-p,p],1)


def weather_features(x,m,mode):
    slots = x['slots']
    if mode=='daily':
        slots = slots.mean(1,keepdim=True).expand_as(slots)
    if mode=='stale':
        slots = torch.cat([slots[:1],slots[:-1]])
    base = x['base'][:,None].expand(-1,4,-1)
    return torch.cat([z(slots,m),base,torch.ones_like(base[:,:,:1])],2)


def rain_probability(a,w):
    # Conditional first-occurrence hazards with shared coefficients and lead offsets.
    h = a@w[:-4]+w[-4:]
    survival = -F.softplus(h).sum(1)
    return torch.stack([survival.exp(),-torch.expm1(survival)],1)


def fit_rain(a,y,seed):
    torch.manual_seed(seed)
    w = (.01*torch.randn(a.size(2)+4,device=a.device,dtype=a.dtype)).requires_grad_()
    with torch.no_grad():
        w[-5] = -2.5
    opt = torch.optim.LBFGS([w],max_iter=160,line_search_fn='strong_wolfe',tolerance_change=1e-10)
    def objective():
        opt.zero_grad()
        p = rain_probability(a[:len(y)],w)
        loss = F.nll_loss(p.clamp_min(1e-12).log(),y,reduction='sum')
        loss = loss+5*(w[:-5].square().sum()+w[-4:].square().sum())
        loss.backward()
        return loss
    opt.step(objective)
    return w.detach()


def memory(x,m,labels,mode):
    a = x['anchor']
    if mode=='stale':
        a = torch.cat([a[:1],a[:-1]]).clone()
        a[:,4:8] = x['base']
    tr = torch.arange(m,device=a.device)
    ix = torch.arange(m,len(a),device=a.device)
    cost = sum(distance(z(v,m),ix,tr) for v in [a[:,:4],a[:,4:8],a[:,8:]])
    return read(-cost,labels.expand(len(ix),-1),2,32)[0]


def shift(a):
    return torch.cat([a[:1],a[:-1]])


def views(kind,x,m,mode):
    """Map observations to location, scale, exposure, with restricted information flow."""
    base = x['base']
    events = x['events']
    if mode=='stale':
        events = shift(events)
    if kind=='level':
        # Retrospective proxy releases are separated from current measurements.
        loc = base
        if mode=='open':
            loc = torch.cat([base,events],1)
        if mode=='daily':
            loc = base[:,:1]
        if mode=='stale':
            loc = shift(base)
        return z(loc,m),z(x['scale'],m),x['sessions']
    if kind=='delayed':
        slots = x['slots'] if mode!='stale' else shift(x['slots'])
        loc = torch.cat([events[:,:1],slots],1)
        if mode=='daily':
            loc = events
        if mode=='history':
            loc = base
        if mode=='open':
            loc = torch.cat([loc,base,x['scale']],1)
        return z(loc,m),z(x['scale'],m),x['sessions']
    if kind=='synchronous':
        # Split direction from arrival. Announcements, dispersion, and term structure
        # are allowed to alter the arrival odds but not the conditional sign.
        cal,curve,slots = x['calendar'],x['curve'],x['slots']
        if mode=='stale':
            cal,curve,slots = map(shift,(cal,curve,slots))
        if mode=='daily':
            cal,slots = 0*cal,0*slots
        if mode=='no_schedule':
            cal = 0*cal
        if mode=='history':
            return base,base,None
        timing = torch.cat([curve,slots,cal],1)
        risk = torch.cat([events,z(timing,m)],1)
        return (risk if mode=='open' else events),risk,None
    raise ValueError(kind)


def flat_features(kind,x,m):
    if kind=='occurrence':
        return torch.cat([x['base'],z(x['events'],m),x['valid'],z(x['slots'].flatten(1),m)],1)
    loc,scale,n = views(kind,x,m,'main')
    if n is None:
        return scale
    return torch.cat([loc,scale,n[:,None]],1)


def model(kind,x,m,seed,mode,state,y=None,actual=None):
    """A saved state may be used without y/actual. Only the empirical bank stores train labels."""
    train = y is not None
    k = 3 if kind in ('delayed','synchronous') else 2
    def linear(a,key,joint):
        if train:
            w,ind,_ = fit(a[:m],y,k,seed,joint)
            state[key],state[key+'_order'] = w,ind
        return distribution(a[m:],state[key],state[key+'_order'],joint)
    if mode=='direct':
        return linear(flat_features(kind,x,m),'direct',True)
    if kind=='occurrence':
        if mode=='history':
            return linear(x['base'],'history',True)
        a = weather_features(x,m,mode)
        if train:
            state['hazard'] = fit_rain(a,y,seed)
            state['labels'] = y
        p = rain_probability(a[m:],state['hazard'])
        if mode=='open':
            return p
        # Separate calibration of case-based prevalence and first-hit likelihood.
        return memory(x,m,state['labels'],mode),p
    loc,v,n = views(kind,x,m,mode)
    if n is None:
        risk = linear(v,'arrival',False)
        conditional = linear(loc,'sign',False)
        assert state['sign_order'][0].item()==state['arrival_order'][0].item()==1
        tail = conditional[:,[0,2]]
        tail = tail/tail.sum(1,keepdim=True).clamp_min(1e-25)
        q = (1-risk[:,1:2])*tail
        return torch.stack([q[:,0],risk[:,1],q[:,1]],1)
    if train:
        state['theta'] = anchor(loc,v,n,actual,k,seed)[-1]
    w = state['theta']
    a = loc.shape[1]
    mu = loc[m:]@w[:a]+w[a]
    sd = (v[m:]@w[a+1:-1]+w[-1]).clamp(-6,6).exp()*n[m:].clamp_min(1).sqrt()
    if k==2:
        return binary(cdf(mu/sd))
    lo,hi = cdf((-1-mu)/sd),cdf((mu-1)/sd)
    p = torch.stack([lo,1-lo-hi,hi],1)
    return torch.where((n[m:]==0)[:,None],p.new_tensor([0.,1.,0.]),p).clamp_min(0.)


def choose(pairs,cal_y,ncal):
    """A single weight shared by seeds. Ties favor the anchor. Only calibration labels."""
    import ground_data as gd
    scores = []
    for w in (0.,.25,.5,.75,1.):
        value = np.mean([gd.metrics(cal_y,((1-w)*a[:ncal]+w*b[:ncal]).argmax(1).cpu().numpy(),2)['macro_f1']
                         for a,b in pairs])
        scores.append(float(value))
    return .25*int(np.argmax(scores)),scores


def combine(pair,w):
    a,b = pair
    return a*(1-w)+b*w


def decide(kind,p,ncal):
    # Binary decisions preserve the physically defined zero boundary.
    return policy(p,ncal) if p.shape[1]==3 else p.argmax(1)


def protect(p,dec,vote,eligible,cal_y,ncal):
    """Admit the same five-shot reader only in an ambiguous region supported in calibration."""
    import ground_data as gd
    k = p.shape[-1]
    yy = np.asarray(cal_y)
    # Non-skill cases cannot choose any language gate.
    if not eligible or len(np.unique(yy))<k:
        return 0.,[]
    q = p[:,:ncal]
    rows = []
    for w in (0.,.05,.1,.2,.3,.4):
        pred = update(q,dec[:,:ncal],vote[:,:ncal],w).cpu().numpy()
        s = [gd.metrics(yy,a,k) for a in pred]
        rows.append([float(np.mean([r[col] for r in s])) for col in ('macro_f1','balanced_accuracy','kappa')])
    # No calibration gain can override harm on a second metric.
    allowed = [i for i,v in enumerate(rows) if np.all(np.asarray(v)>=rows[0])]
    best = max(allowed,key=lambda i:rows[i][0])
    return (0.,.05,.1,.2,.3,.4)[best],rows


def update(p,dec,vote,w):
    # Keep a cost-sensitive class if the two highest probabilities do not include it.
    top = p.topk(2,dim=-1)
    ambiguous = (top.values[...,0]-top.values[...,1]<w)
    competitive = (top.indices==dec[...,None]).any(-1)&(top.indices==vote[...,None]).any(-1)
    return torch.where(ambiguous & competitive,vote,dec)


def serve(kind,x,m,ncal,state,vote,weight,margin):
    """Standalone locked inference from encoded prefix and fitted state."""
    p = model(kind,x,m,None,'main',state)
    if isinstance(p,tuple):
        p = combine(p,weight)
    dec = decide(kind,p,ncal)
    return p,update(p,dec,vote,margin)
