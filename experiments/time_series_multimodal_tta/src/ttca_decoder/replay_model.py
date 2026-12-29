"""A single TimeCAP-anchored ordinal readout with two switchable interventions."""
from types import SimpleNamespace
import numpy as np
import torch
from agent_joint import weather_query
from paper_evidence import align, sources
from unify_model import increments, distribution, WIDTH
from unify_queries import query, Query

BETA = .5
RIDGE = 1.  # penalty for mean squared error after training-only z scaling
FLOOR = 1.e-7


def native(d, start, dev):
    """No external source, calendar, or proxy. Only the original numerical windows."""
    if d.group == 'weather':
        return None
    local = SimpleNamespace(ds=d.ds, group=d.group, x=d.x[start:],
                            sessions=np.ones(len(d.ids)-start), pivot=np.zeros(len(d.ids)-start))
    return query(local, dev)


def proxy_shift(d, e, dev):
    """Translate asynchronous proxy changes to standardized displacement, never class logits."""
    def matrix(x):
        return torch.as_tensor(x,device=dev,dtype=torch.float64)
    valid = e.ok.all(1)
    if d.group == 'finance':
        col = 2 if d.ds.endswith('nikkei') else 0
        level = 100*matrix(d.x[:,:,col]).log()
        _, rms = increments(level)
        scale = (rms[:,0]*matrix(d.x[:,-2,1])/np.sqrt(252.)).clamp_min(1.e-8).sqrt()
        if col == 2:
            delta = 100*torch.log1p(matrix(e.p)/100)/scale
            return delta.float(), dict(role='currency_adjusted_after_Tokyo_move')
        # Synchronous funds: only relative returns, excluding the target's own raw return.
        x = matrix(e.events[:,1+e.ok.shape[1]:])
    else:
        level = matrix(d.x[:,:,3])
        _, rms = increments(level)
        scale = rms[:,0]
        # Four chronological first releases of the national weighted outpatient series.
        x = matrix(e.events[:,:4]).diff(dim=1)
    # Both adjacent input windows must belong to training. Last training window is excluded.
    train = d.tr[:-1][valid[d.tr[:-1]]]
    assert len(train)>x.size(1) and np.isin(train+1,d.tr).all()
    center = x[train].mean(0)
    sd = x[train].std(0,unbiased=False).clamp_min(1.e-8)
    z = (x-center)/sd
    fit = z[train]
    y = level[train+1,-1]-level[train,-1]
    gram = fit.T@fit/len(train)+RIDGE*torch.eye(x.size(1),device=dev,dtype=fit.dtype)
    coef = torch.linalg.solve(gram,fit.T@(y-y.mean())/len(train))
    delta = (z@coef)/scale
    delta[~valid]=0.
    return delta.float(),dict(role='training_only_change_projection',n=len(train),
                     last_input=str(d.dates[train[-1]+1]),penalty=RIDGE,
                     mean=center.tolist(),sd=sd.tolist(),coef=coef.tolist())


def acquire(d, start, dev, folder):
    """Only this entry point has access to external observations."""
    e = align(d,folder)
    available=e.issued!=''
    assert np.array_equal(available,e.ok)
    limit=e.cut[:,None]
    late=e.issued>limit if d.group=='finance' else e.issued>=limit
    assert not (available & late).any()
    src=sources(folder,d.ds)
    if d.group=='weather':
        q=weather_query(src,d.dates[start:],dev)
        ok=e.ok[start:,:2].any(1)
        shift=None
        trace=dict(role='four_precipitation_slots',order='18 UTC then 12 UTC',taf_used=False)
    else:
        if d.group=='finance':
            assert (e.cut<d.dates).all()
        delta,trace=proxy_shift(d,e,dev)
        shift=delta[start:,None,None]
        ok=e.ok[start:].all(1)
        q=None
    trace.update(codes=[r['code'] for r,frame in src],available=int(ok.sum()),n=len(ok))
    return SimpleNamespace(weather=q,shift=shift,ok=torch.tensor(ok,device=dev),trace=trace,
                           issued=e.issued[start:],cutoff=e.cut[start:])


def timecap_query(score, history):
    """The inverse-normal transform returns exactly the original ordinal probabilities."""
    p=score.double().softmax(1)
    assert p.size(1) in (2,3)
    cdf=p[:,:1] if p.size(1)==2 else torch.stack((p[:,0],p[:,0]+p[:,1]),dim=1)
    u=torch.special.ndtri(cdf.clamp(1.e-12,1-1.e-12)).float().unsqueeze(-1)
    if history is None:
        n=len(score)
        return Query(u.new_zeros(n,WIDTH),u.new_zeros(n,1),u)
    return Query(history.h,history.mask,u)


def event_probability(q, net):
    if net is None:
        # No conditional decoder: Gaussian reference and independent slots.
        return distribution(torch.special.ndtr(q.cuts).prod(-1))
    return net.probabilities(*q)


def readout(score, history, *, evidence=None, net=None):
    """No training or selection. Both switches off gives the exact released decision."""
    if net is None and evidence is None:
        return score,score.softmax(-1)
    q=history if net is not None and history is not None else timecap_query(score,history)
    prior=q
    if evidence is not None:
        if evidence.weather is not None:
            q=evidence.weather
        else:
            q=Query(q.h,q.mask,q.cuts-evidence.shift)
    p=event_probability(q,net)
    if evidence is not None and not evidence.ok.all():
        fallback=event_probability(prior,net) if net is not None else score.softmax(-1)
        p=torch.where(evidence.ok[:,None],p,fallback)
    assert torch.isfinite(p).all() and (p>=0).all()
    assert q.cuts.ndim==3 and (q.cuts.diff(dim=1)>0).all()
    # Equal geometric weights in one normalized score. Centering is optional for argmax.
    logits=(1-BETA)*score+BETA*p.double().clamp_min(FLOOR).log()
    return logits,logits.softmax(-1)
