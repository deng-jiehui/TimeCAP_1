"""Price and precommit a forecast for every possible answer to an external question, including no report."""
from value_native import (TASKS,SEED,SEEDS,OUT,Path,np,Counter,defaultdict,lru_cache,read,sha,names,
        ArgumentParser,DEPLOY,posterior,absent,strict,priors,move,unpack,
        phases,limit,freeze,review_calibration,training,similarity,features,lead,periods,pay,settings)
from value_credit import publication
from value_surprise import EPS
from value_data import table,publish,digest,utc,monotonic
from value_exchange import receipts
import value_native,value_shared,value_credit,value_repeatable

SUPPORT=8.
SPLIT=value_repeatable.FRACTION
SIZES=np.array([0.,.5,1.])
SOURCES=('word','field','native')
DEFAULT='joint'


@lru_cache(12)
def reading(t,stage,source):
    """Only the chosen response may be passed to the decision. The full array permits offline replay."""
    if source=='native':
        z,a,defs,signals,ok=unpack(t,stage,'both')
        d=move(z['p'],signals,1.).mean(0)-z['p'].mean(0)[:,None]
        blank=unpack(t,stage,'header')[3]
        title=move(z['p'],blank,1.).mean(0)-z['p'].mean(0)[:,None]
        raw=d
    else:
        z,a,defs,b=(value_shared.scores if source=='word'else receipts)(t,stage)
        d=b['context']-b['blind']
        title=b['blind']-z['p'].mean(0)[:,None]
        raw=b['context']-z['p'].mean(0)[:,None]
        ok=b['eligible']
    return z,a,defs,dict(default=d,header=title,raw=raw),ok


def support(t,stage,source,channel,loader,random):
    rows=defaultdict(list)
    ref=limit(t,stage)
    for s in phases(stage):
        z,a,defs,x,ok=loader(t,s,source)
        keep=z['end']<ref
        assert keep.any()
        signal=x[channel]
        d=signal[keep]
        valid=ok[keep]&(abs(d).max(-1)>EPS)
        y=training(t)[z['ix'][keep]]
        if random:y=np.random.default_rng(SEED).permutation(y)
        rows['defs'].append(defs)
        rows['y'].append(y)
        rows['answer'].append(np.where(valid,d.argmax(-1),-1))
        rows['x'].append(np.column_stack([features(z)[keep],lead(z)[keep]]))
        for k in ('p','off','slope','pred'):rows[k].append(z[k][:,keep])
        for k in ('ids','times','end','ix'):rows[k].append(z[k][keep])
    keys=rows.pop('defs')
    defs=keys[-1]
    wanted=names(defs)
    for j,ls in enumerate(keys):
        other=names(ls)
        if other==wanted:continue
        r=rows['answer'][j];out=np.full((len(r),len(wanted)),-1,int)
        for c,name in enumerate(wanted):
            if name in other:out[:,c]=r[:,other.index(name)]
        rows['answer'][j]=out
    h={key:np.concatenate(v,axis=int(key in ('p','off','slope','pred')))for key,v in rows.items()}
    assert max(h['end'])<ref and len(h['ids'])==len(set(h['ids']))
    return h,defs


def subset(d,mask):
    return {k:(v[:,mask]if k in ('p','off','slope','pred')else v[mask])for k,v in d.items()}


def channel_fit(hist,x,local=True):
    """Estimate P(answer=a|class=k, report observed, pre-search state). No current lookup used here."""
    k=hist['p'].shape[-1]
    n,m=hist['answer'].shape
    if local:w=similarity(x,hist['x'])
    else:w=np.ones((len(x),len(hist['x'])))
    label=np.eye(k)[hist['y']]
    emitted=hist['answer'][:,:,None]==np.arange(k)
    joint=emitted[:,:,:,None]*label[:,None,None,:]
    counts=(w@joint.reshape((n,-1))).reshape(len(x),m,k,k)
    seen=counts.sum(2,keepdims=True)
    total=seen.sum(-1,keepdims=True)
    average=(counts.sum(-1,keepdims=True)+1./k)/(total+1.)
    prob=(counts+SUPPORT*average)/(seen+SUPPORT)
    coverage=total[...,0,0]/(w.sum(1,keepdims=True)+SUPPORT)
    np.testing.assert_allclose(prob.sum(-2),1.,atol=2.e-9)
    return prob,coverage


def outcomes(p,likelihood):
    # axes are seed, time, question, possible answer, target class.
    before=p[:,:,None,None,:]
    joint=before*likelihood[None]
    mass=joint.sum(-1)
    after=joint/mass[...,None]
    np.testing.assert_allclose(mass.sum(-1),1.,atol=1.e-9)
    # Expected posterior is exactly the original forecast. No unconditioned recalibration.
    check=(mass[...,None]*after).sum(-2)
    np.testing.assert_allclose(check,np.broadcast_to(before[:,:,:,0],check.shape),atol=1.e-10)
    return after,mass


def expected(z,p,branch,mass,coverage):
    """Pre-response value on the original rolling decision and on the quadratic probability score."""
    theta=z['off'][:,:,None,None,:]+z['slope'][:,:,None,None,:]*branch
    index=z['pred'][:,:,None,None,None]
    fixed=np.take_along_axis(theta,index,axis=-1)[...,0]
    utility=(mass*(theta.max(-1)-fixed)).sum(-1).mean(0)*64.*coverage
    probabilistic=.5*(mass*((branch-p[:,:,None,None,:])**2).sum(-1)).sum(-1).mean(0)*coverage
    return np.maximum(0.,utility),np.maximum(0.,probabilistic)


def answer(p,branch,observed):
    a=np.maximum(observed,0)[None,:,:,None,None]
    before=p[:,:,None]
    real=np.take_along_axis(branch,a,axis=3)[:,:,:,0]
    return np.where(observed[None,:,:,None]>=0,real,before)


def validate(h,early,later,rule,local):
    train=subset(h,early)
    test=subset(h,later)
    assert train['end'].max()<test['times'].min()
    q,_=channel_fit(train,test['x'],local)
    full,_=outcomes(test['p'],q)
    observed=answer(test['p'],full,test['answer'])
    p=test['p'][:,:,None,None]
    available=p+SIZES[:,None]*(observed[:,:,:,None]-p)
    gain=pay(test,test['y'],available,rule)
    assert (gain[...,0]==0.).all()and (gain[test['answer']<0]==0.).all()
    return test,gain


def price(z,h,rule,selection,local=True):
    x=np.column_stack([features(z),lead(z)])
    L,coverage=channel_fit(h,x,local)
    p=z['p']
    branch,mass=outcomes(p,L)
    early,later=periods(h['times'],h['end'],True)
    hold,reward=validate(h,early,later,rule,local)
    w=similarity(x,hold['x']) if local else np.ones((len(x),len(hold['x'])))
    empirical=(w@reward.reshape((len(hold['x']),-1))).reshape(len(x),reward.shape[1],-1)
    empirical/=w.sum(-1)[:,None,None]+SUPPORT
    best=empirical.max(-1)
    rate=SIZES[empirical.argmax(-1)]
    if selection in ('prior','soft'):rate=1.+0.*best
    selected=p[:,:,None,None,:]+rate[:,:,None,None]*(branch-p[:,:,None,None,:])
    decision,proper=expected(z,p,selected,mass,coverage)
    change=decision>EPS
    if selection=='empirical':score=best
    elif selection=='calibrated':score=np.sqrt(best*(decision+proper))
    elif selection=='change':score=np.sqrt(best*decision)
    elif selection=='prior':score=decision
    elif selection=='soft':score=proper
    elif selection=='useful':score=best*change
    else:raise ValueError(selection)
    return dict(score=score,coverage=coverage,table=selected,mass=mass,answer_value=proper,
             utility=decision,actual=empirical,rate=rate,authority=change)


def develop(t,stage,source='word',variant='change',loader=reading):
    channel=variant if variant in ('raw','header')else 'default'
    hist,old=support(t,stage,source,channel,loader,variant=='shuffle')
    z,a,defs,x,valid=loader(t,stage,source)
    assert not(set(z['ids'])&set(hist['ids']))
    if names(old)!=names(defs):
        known=names(old)
        temp=np.full((len(hist['ids']),len(defs)),-1,int)
        for j,name in enumerate(names(defs)):
            if name in known:temp[:,j]=hist['answer'][:,known.index(name)]
        hist=dict(hist,answer=temp)
    rule=variant if variant in ('proper','literal','hard')else DEFAULT
    selection=variant if variant in ('empirical','calibrated','change','prior','soft','useful')else 'change'
    ctx=price(z,hist,rule,selection,variant!='flat')
    availability=np.array([d['status']in ('dynamic','search')for d in defs])
    ctx['score'][:,~availability]=-np.inf
    signal=x[channel]
    seen=valid&(abs(signal).max(-1)>EPS)
    answers=np.where(seen,signal.argmax(-1),-1)
    return dict(ctx,z=z,a=a,defs=defs,ok=seen,code=answers,channel=channel,source=source)
