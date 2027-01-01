"""A/B test how much of a forecast revision comes from reading the passage, holding request and rate fixed."""
from value_discount import (TASKS,SEEDS,SEED,Path,sha,read,OUT,np,strict,posterior,mix,offer,
           publication,select,action,receipts,freeze,review_calibration,STAGES,ArgumentParser,
           EPS,TRIAL as PREVIOUS,report,issues)
from value_trials import mark,result,pick,absent
from value_analogue import condition,revision
from value_exchange import priors
import value_discount

TRIAL='bridge'
METHODS=('raw','shadow','log','mass','center','ordered','uniform','null','ranking')
POLICIES=('expert','robot','joint','free','naive')


def simplex(x):
    order=np.sort(x,axis=-1)[...,::-1]
    masses=(np.cumsum(order,axis=-1)-1.)/np.arange(1,x.shape[-1]+1)
    last=np.maximum(0,(order>masses).sum(-1)-1)
    cut=np.take_along_axis(masses,last[...,None],-1)
    return np.maximum(x-cut,0.)


def revise(p,q,shadow,alpha,method):
    """Preserve a zero-evidence update exactly even if the control is a poorly calibrated forecast."""
    active=alpha>0.
    z=np.where(active[...,None],q,p)
    b=np.where(active[...,None],shadow,p)
    d=z-b
    if method=='raw':return mix(p,z,alpha)
    if method=='shadow':return mix(p,b,alpha)
    if method=='null':return p.copy()
    if method=='uniform':out=mix(p,p+d,alpha)
    if method in ('center','mass','ranking'):
        # If p + d is not a probability vector, move along the same ray as far as feasible.
        minimum=np.min(np.where(d<0,p/np.maximum(-d,EPS),1.),axis=-1)
        stretch=np.minimum(1.,np.maximum(0.,minimum))
        if method=='mass':step=stretch*alpha
        elif method=='center':step=np.minimum(stretch,alpha)
        else:step=np.minimum(stretch,np.sqrt(alpha))
        out=np.maximum(p+step[...,None]*d,0.)
    elif method in ('log','ordered'):
        ratio=np.log(np.maximum(z,EPS))-np.log(np.maximum(b,EPS))
        rate=alpha if method=='log'else np.sqrt(alpha)
        out=condition(p,revision(p,ratio,1.),rate)
    elif method=='uniform':out=simplex(out)
    else:raise KeyError(method)
    keep=(~active)|(np.max(abs(d),-1)==0.)
    return np.where(keep[...,None],p,out)


def get(z,traces,q,b,method,rate=None):
    if rate is None:rate=traces['step']
    rate=np.broadcast_to(rate,z['pred'].shape)
    p=revise(z['p'],q,b,rate,method)
    changed=np.any(z['p']!=p,axis=-1)
    out=dict(traces,p=p,pred=posterior(z,p),step=np.where(changed,rate,0.))
    strict(z,out)
    return out


def suite(t,stage):
    saved=result(PREVIOUS,t,stage)
    z,a,defs,forecast=receipts(t,stage)
    out=dict(routine=absent(z))
    rows=np.arange(len(z['ids']))
    np.testing.assert_array_equal(saved['ids'],z['ids'])
    for tag in POLICIES:
        r=pick(saved,tag)
        col=r['request'][0].clip(min=0)
        assert (r['request']==r['request'][0]).all()
        q=forecast['context'][rows,col]
        b=forecast['blind'][rows,col]
        allowed=r['observed']&forecast['eligible'][rows,col]
        assert not ((r['step']>0.)&~allowed).any()
        for method in METHODS:
            rec=get(z,r,q,b,method)
            if method=='raw':np.testing.assert_array_equal(r['p'],rec['p'])
            out[tag+'_'+method]=rec
        previous=priors(z)
        ok=allowed&allowed[:,previous]&(previous>=0)
        for method in ('log','uniform','ordered'):
            out[tag+'_matched_'+method]=get(z,r,q,b,method,ok*r['step'])
            out[tag+'_past_'+method]=get(z,r,q[previous],b[previous],method,ok*r['step'])
            earlier=forecast['earlier'][rows,col]
            dated=forecast['vintage'][rows,col]*r['step']
            out[tag+'_newer_'+method]=get(z,r,q,b,method,dated)
            out[tag+'_older_'+method]=get(z,r,earlier,b,method,dated)
    return out


def run(stage):
    cfg=dict(source=sha(mark(PREVIOUS,stage)),measures=sha(report(stage)),delivered=sha(issues(stage)),
               upstream=sha(Path(value_discount.__file__)),code=sha(Path(__file__)),seed=SEED)
    freeze(TRIAL,stage,cfg,suite,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
