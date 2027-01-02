"""Learn what a settled fact would mean to a forecast, then discount it by live predictability."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,TRAINED,MISPAIRED,AVERAGE,
    AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,estimates,inputs,regions,SPEC,combine,prior,
    TRAIN,EARLY,CLOSE,batches,subset_,possible,pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,control,normal,shift,fit_step,
    SUMMARY,run,credit,witnesses)
from value_soloarchive import (weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,
    evaluate_actions,infer,unique_int)
import value_crosscredit,value_crossforecast,value_actionloss,value_assimilate,value_casereturn
import value_topicvalue,value_replyorder,value_purchases

BRIDGE='forward'
DIRECT='plain'
FALSE='displaced'
REVERSE='scramble'
FALLBACK='typical'
PLANS=(BRIDGE,DIRECT,FALSE,REVERSE,FALLBACK)
TICKET=WORK/'settle'
STORE=BANK/'settle'
TERMS=('gain','delta','active','changed')
SIZE=192


def indices(t):
    d=credit(t)
    return np.column_stack(np.nonzero(d['usable']))


def claims(t,rows,ix,axes=(TRAINED,)):
    p=archive(t);i=aligned(t,ix);s,j,k=rows.T
    assert (i>=0).all()
    u=i[:,None]
    start=p['time'][u]
    bill=p['bill'][u,s]
    stamp=p['when'][u,s]
    first=p['first'][u,s]
    outcome={name:p[name][u,s,j,k].astype(float)for name in axes}
    rate=p[AVERAGE][u,s,j,k].astype(float)
    assert np.all(stamp<start)and np.all(p['through'][i]<start[:,0])
    for name,v in outcome.items():
        np.testing.assert_equal(np.isfinite(v),np.isfinite(rate))
        assert np.all(~np.isfinite(v)|first)
    # A request can find an original document but fail to produce a supported event estimate.
    when=np.where(first,np.maximum(stamp,p['through'][u]),0)
    return dict(**outcome,base=rate,latest=when,seen=first,bill=np.where(first,bill,0),
                known=first.astype(int),valid=np.isfinite(rate),time=start[:,0])


def slide(x,known):
    rotated=x.copy()
    for j in range(x.shape[1]):
        pos=np.flatnonzero(known[:,j])
        if len(pos):rotated[pos,j]=np.roll(x[pos,j],len(pos)//2)
    return rotated


def foundation(p,y,event,reverse=False):
    # Only mature external observations. Never provide the later event itself to the predictor.
    ok=np.isfinite(event)
    a=slide(event,ok)if reverse else event
    x=control(p,p[:0],np.where(ok,a,0.),ok)
    count=ok.sum(0);hits=np.nansum(a,0)
    usable=(count>=K)&(hits>0)&(hits<count)
    q=(hits+.5)/(count+1.)
    sd=np.sqrt(q*(1.-q))
    b=fit_step(p,x/sd,y)
    return dict(x=x,valid=ok,known=usable,sd=sd,beta=b)


def update(p,q,fact,idx,past,recent,kind=BRIDGE):
    assert kind in PLANS and kind!=DIRECT
    field=MISPAIRED if kind==FALSE else TRAINED
    n=len(p)
    # The historical rate is common to both sides. A current report has to add something to it.
    difference=np.concatenate([v[field]-v['base']for v in (past,recent)])
    if kind==FALLBACK:difference=np.where(np.isfinite(difference),0.,np.nan)
    good=np.isfinite(difference)
    x=control(p,q,np.nan_to_num(difference),good)
    eligible_=fact['valid'][:,idx]&good[:n]
    used=np.where(eligible_,x[:n],0.)
    exposure=(used**2).sum(0)
    covariance=(used*fact['x'][:,idx]).sum(0)
    enough=(eligible_.sum(0)>=K)&(exposure>TOL)&fact['known'][idx]
    multiplier=np.where(enough,np.clip(covariance/np.maximum(exposure,TOL),0.,1.),0.)
    active=good[n:]&(multiplier>0)
    z=x[n:]*multiplier/fact['sd'][idx]
    out=shift(z,fact['beta'][idx])
    delta=out/np.maximum(1.,np.abs(out).max(-1,keepdims=True)/MAXIMUM)
    assert not np.any(delta[~active])and np.max(np.abs(delta),initial=0.)<=MAXIMUM+TOL
    return delta,active,multiplier


def test_pair(z,v,rows,settlements,history,live,kind,reverse=False):
    p=z['p'].mean(0);q=v['p'].mean(0)
    if kind==DIRECT:
        x,ok=infer(p,z['y'],history[TRAINED],q,live[TRAINED])
        return x,ok,np.ones(x.shape[1])
    _,j,k=rows.T
    targets,idx=np.unique(j*settlements.shape[2]+k,return_inverse=True)
    facts=settlements.reshape(len(p),-1)[:,targets]
    auxiliary=foundation(p,z['y'],facts,reverse or kind==REVERSE)
    return update(p,q,auxiliary,idx,history,live,kind)


def matrix(t,rows,version):
    z=combine(t)
    axes=(TRAINED,MISPAIRED)if version==FALSE else (TRAINED,)
    d=claims(t,rows,z['ix'],axes);np.testing.assert_equal(d['time'],z['times'])
    segments=[]
    for index,new in batches(z):
        if z['phase'][new[0]]!=1:continue
        a=subset_(z,index);b=subset_(z,new)
        cutoff=int(b['times'].min())
        assert a['end'].max()<cutoff and (z['phase'][new]==1).all()
        truth,due=witnesses(t,a['ix'],cutoff)
        assert due.max()<cutoff
        old={k:v[index]for k,v in d.items()};fresh={k:v[new]for k,v in d.items()}
        u,ok,amp=test_pair(a,b,rows,truth,old,fresh,version)
        assert not np.any(ok&~fresh['valid'])
        head=int(a['end'].max())
        z_=pay(b,u)
        segments.append(z_|dict(hit=ok,shift=u,index=new,ids=b['ids'],through=np.full(len(new),head),
                 verified=np.full(len(new),int(due.max())),weight=np.broadcast_to(amp,ok.shape)))
    ledger={k:np.concatenate([q[k]for q in segments])for k in segments[0]}
    origin=ledger['index']
    target=subset_(z,origin)
    assert np.all(np.maximum(ledger['through'],ledger['verified'])<target['times'])
    a=accepted(target,ledger)
    return dict(**{k:a[k]for k in TERMS},ready=ledger['hit'],weights=ledger['weight'],
        scale=amounts(ledger),returned=d['seen'][origin],valid=d['valid'][origin],cal=ledger['p'],
        end=target['end'],ids=target['ids'],through=ledger['through'],checked=ledger['verified'])


def forecast(t,rows,z,kind):
    h=combine(t)
    cut=int(z['times'].min())
    assert h['end'].max()<cut
    y,due=witnesses(t,h['ix'],cut)
    axes=(TRAINED,MISPAIRED)if kind==FALSE else (TRAINED,)
    before=claims(t,rows,h['ix'],axes);now=claims(t,rows,z['ix'],axes)
    np.testing.assert_equal(z['times'],now['time'])
    u,ready,scale=test_pair(h,z,rows,y,before,now,kind)
    assert not np.any(ready&~now['valid'])
    return dict(x=u,ready=ready,seen=now['seen'],bill=now['bill'],known=now['known'],
           latest=np.where(now['seen'],np.maximum(now['latest'],max(h['end'].max(),due.max())),0),
           valid=now['valid'],regress=np.broadcast_to(scale,ready.shape))


def spec():
    return dict(code=sha(Path(__file__)),older=sha(SUMMARY),seed=SEED,seeds=list(SEEDS),
        models=list(PLANS),batch=SIZE,training=UNIT,ridge=RIDGE,cap=MAXIMUM,tolerance=TOL,
        minimum=K,uses=ENOUGH,premium=PREMIUM,links=[sha(Path(m.__file__))for m in
            (value_crosscredit,value_crossforecast,value_actionloss,value_assimilate,value_casereturn,
               value_topicvalue,value_replyorder,value_purchases)])
