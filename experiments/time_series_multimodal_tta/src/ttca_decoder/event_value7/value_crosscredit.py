"""Two independent training signals: association of the outcome, predictive skill of the report."""
from value_crossforecast import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    file as estimates,inputs,regions)
from value_gaugeupdate import (SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order)
import value_crossforecast,value_actionloss,value_recordpanel,value_casequestions,value_gaugeask

DESK=WORK/'older'
VAULT=BANK/'older'
SUMMARY=DESK/'complete.json'


def witnesses(t,ix,cut):
    z=panel(calendar(t));i=aligned(t,ix)
    assert (i>=0).all()
    # This archive contains external settlements only. Eligibility uses strict as-of times twice.
    j=scope(t);src=np.ix_(i,j)
    due=z['due'][src]
    mask=(due>0)&(due<cut)&value_crossforecast.once(z['witness'])[src]
    data=np.where(mask[:,:,None],z['y'][src],np.nan)
    assert np.isin(data[mask],(0.,1.)).all()
    return data,np.where(mask,due,0)


def skill(hits,prob,base,y):
    # Cost of failed requests stays in the denominator. No target labels enter this comparison.
    assert prob.shape==base.shape and prob.ndim==4 and hits.shape==prob.shape[:2]
    approved=np.isfinite(prob)&np.isfinite(base)&np.isfinite(y[:,None])&hits[:,:,None,None]
    assert not np.any(approved&~hits[:,:,None,None])
    difference=(y[:,None]-base)**2-(y[:,None]-prob)**2
    raw=np.where(approved,difference,0.)
    size=approved.sum(0)
    return size,raw.sum(0)/len(y),raw.sum(0)/np.sqrt(1.+(raw**2).sum(0))


def association(p,y,z):
    assert z.ndim==3 and len(p)==len(z)==len(y)
    t=z.reshape(len(z),-1);valid=np.isfinite(t)
    x=control(p,p[:0],np.nan_to_num(t),valid)
    total=valid.sum(0);freq=np.nansum(t,axis=0)
    enough=(total>=K)&(freq>0)&(freq<total)
    err=np.eye(p.shape[-1])[y]-p
    # For target b against a, compare their probability residuals. Association has the sign of b-a.
    pairs=err[:,None,:]-err[:,:,None]
    g=pairs.reshape(len(z),-1)
    numerator=x.T@g
    denom=np.sqrt((x*x).sum(0)[:,None]*(valid.T.astype(float)@(g*g)))
    corr=np.divide(numerator,denom,out=np.zeros_like(numerator),where=denom>0.)
    corr[~enough]=0.
    assert abs(corr).max()<=1.+TOL
    shape=z.shape[1:]
    return total.reshape(shape),enough.reshape(shape),corr.reshape((*shape,p.shape[-1],p.shape[-1]))


def fit(t):
    z=combine(t);first=z['phase']==0
    z=subset_(z,np.flatnonzero(first))
    cutoff=int(prior(t,TRAIN)['times'].min())
    d=archive(t)
    y,due=witnesses(t,z['ix'],cutoff)
    pos=aligned(t,z['ix'])
    np.testing.assert_equal(z['times'],d['time'][pos])
    assert z['end'].max()<cutoff and due.max()<cutoff and (d['through'][pos]<z['times']).all()
    counts,valid,corr=association(z['p'].mean(0),z['y'],y)
    n,g,s=skill(d['first'][pos],d[TRAINED][pos],d[AVERAGE][pos],y)
    usable=(n>=K)&valid[None]
    assert n.shape==(len(d['keys']),len(d['entities']),len(d['events']))
    signals=dict(counts=counts,valid=valid,corr=corr,support=n,mean=g,score=s,usable=usable,
        source_count=d['first'][pos].sum(0),ids=z['ids'],last=int(max(z['end'].max(),due.max())),
        start=cutoff,exposures=len(y))
    return signals


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),minimum=K,phase=EARLY,
         data={q[0]:sha(estimates(q[0]))for q in regions()},base=sha(ROUTES),
         modules=[sha(Path(m.__file__))for m in (value_crossforecast,value_actionloss,value_recordpanel)])


def path(t):return VAULT/(t+'.npz')


@lru_cache(1)
def run():
    tic=monotonic();cfg=spec()
    if not SUMMARY.exists():
        assert not (OUT/'frozen.json').exists()
        files={};stats=[]
        for t in TASKS:
            if t not in eligible():continue
            p=DESK/(t+'.json')
            if not p.exists():
                x=fit(t);write_file(path(t),x)
                row=dict(task=t,n=x['exposures'],offered=int(x['valid'].size),available=int(x['valid'].sum()),
                      links=int(x['usable'].size),usable=int(x['usable'].sum()),
                      positive=int((x['usable']&(x['score']>0)).sum()),through=x['last'],first=x['start'])
                publish(p,dict(cfg=cfg,file=sha(path(t)),row=row))
            d=read(p)
            assert d['cfg']==cfg and sha(path(t))==d['file']
            files[t]=sha(p);stats.append(d['row'])
            print(utc(),t,d['row'],flush=True)
        publish(SUMMARY,dict(cfg=cfg,files=files,stats=table(SUMMARY.with_suffix('.csv'),stats),
                             seconds=monotonic()-tic,utc=utc()))
    m=read(SUMMARY);assert m['cfg']==cfg and m['stats']==sha(SUMMARY.with_suffix('.csv'))
    return m


@lru_cache(6)
def credit(t):
    p=DESK/(t+'.json');assert sha(p)==run()['files'][t]and read(p)['file']==sha(path(t))
    with np.load(path(t),allow_pickle=False)as f:return dict(f)


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),run()['seconds'])
