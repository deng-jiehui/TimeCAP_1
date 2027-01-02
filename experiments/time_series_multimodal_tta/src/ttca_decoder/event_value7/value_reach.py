"""Audit pooled outside outcomes. Only earlier fitted witnesses can supply proposal feedback."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import display
from value_topiccredit import split_times
from value_issuelexicon import stable
from value_soloarchive import weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,unique_int
from value_crossoptions import bids
import value_crossforecast,value_crossproposal,value_issuelexicon,value_soloarchive

SCOPE=WORK/'breadth'
CACHE=BANK/'breadth'
ANALYSIS=SCOPE/'audit.json'
PLANS=SCOPE/'feedback.json'
HIST=SCOPE/'history'
DATA=CACHE/'history'
ABSENT=-1


def avg(x,axis):
    n=np.sum(np.isfinite(x),axis=axis)
    out=np.full(n.shape,np.nan)
    np.divide(np.nansum(x,axis=axis),n,out=out,where=n>0)
    return out,n


def features(t,z,cutoff):
    d=archive(t);i=aligned(t,z['ix'])
    assert (i>=0).all()
    np.testing.assert_equal(z['times'],d['time'][i])
    assert np.all(d['through'][i]<z['times'])
    u,dues=witnesses(t,z['ix'],cutoff)
    assert dues.max()<cutoff
    h=d[TRAINED][i].astype(float);base=d[AVERAGE][i].astype(float)
    # Width is number of distinct witness estimates, not the number of newly ordered reports.
    assert np.array_equal(np.isfinite(h),np.isfinite(base))
    assert np.all(~np.isfinite(h)|d['first'][i,:,None,None])
    v,n=avg(u,1)
    pooled,r=avg(h-base,2)
    s=np.isfinite(u[:,None])&np.isfinite(h)
    diff,orders=avg(np.where(s,(u[:,None]-base)**2-(u[:,None]-h)**2,np.nan),2)
    y,w=avg(np.where(s,u[:,None]-base,np.nan),2)
    e,_=avg(np.where(s,u[:,None]-h,np.nan),2)
    gain=y*y-e*e
    return dict(v=v,n=n,observed=r,reported=orders,gain=gain,each=diff,pooled=pooled,
        time=z['times'],end=z['end'],prob=z['p'].mean(0),y=z['y'],through=dues.max(1))


def association(p,y,v):
    ok=np.isfinite(v)
    z=control(p,p[:0],np.nan_to_num(v),ok)
    residual=np.eye(p.shape[-1])[y]-p
    difference=residual[:,None,:]-residual[:,:,None]
    col=difference.reshape(len(p),-1)
    size=np.sqrt((z*z).sum(0)[:,None]*(ok.astype(float).T@(col*col)))
    c=np.divide(z.T@col,size,out=np.zeros(size.shape),where=size>0.)
    c[ok.sum(0)<K]=0.
    return c.reshape(v.shape[1],p.shape[1],p.shape[1])


def score(x):
    filled=np.nan_to_num(x)
    return filled.sum(0)/np.sqrt(1.+(filled**2).sum(0))


def audit(t):
    z=combine(t)
    result=[]
    for phase,next_stage in enumerate((TRAIN,CLOSE)):
        at=int(prior(t,next_stage)['times'].min())
        sub=subset_(z,np.flatnonzero(z['phase']==phase))
        assert sub['end'].max()<at
        f=features(t,sub,at)
        u=f['gain']
        c=association(f['prob'],f['y'],f['v'])
        for j,text in enumerate(archive(t)['events']):
            a=u[:,:,j];b=f['each'][:,:,j];active=np.isfinite(a)
            dated=avg(a,1)[0]
            w=f['reported'][:,:,j]
            present=int(active.any(1).sum())
            result.append(dict(task=t,phase=phase,event=text,number=j,dates=present,total=len(a),
              median_width=float(np.median(w[active]))if active.any()else 0.,
              pooled=float(np.nansum(dated)/len(a)),pooled_days=int(np.sum(dated>0)),
              individual=float(np.nansum(avg(b,1)[0])/len(a)),
              positive=int(np.sum((np.nansum(a,axis=0)>0)&(active.sum(0)>=K))),
              scored=int(np.sum(active.sum(0)>=K)),correlation=float(np.abs(c[j]).max()),
              counts=int(np.isfinite(f['v'][:,j]).sum()),through=int(f['through'].max()),cutoff=at))
    return result


def scheme():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),minimum=K,ridge=RIDGE,
         forecasts={g[0]:sha(estimates(g[0]))for g in regions()},basis=sha(ROUTES),
         modules=[sha(Path(m.__file__))for m in (value_crosscredit,value_crossforecast,value_issuelexicon)])


def diagnose():
    tic=monotonic();p=ANALYSIS.with_suffix('.csv');cfg=scheme()
    if not ANALYSIS.exists():
        assert not (OUT/'frozen.json').exists()
        records=[]
        for t in TASKS:
            if t in eligible():
                rows=audit(t);records.extend(rows)
                print(utc(),t,[(r['phase'],r['number'],round(r['pooled'],4))for r in rows],flush=True)
        publish(ANALYSIS,dict(cfg=cfg,records=table(p,records),seconds=monotonic()-tic,utc=utc()))
    d=read(ANALYSIS)
    assert d['cfg']==cfg and d['records']==sha(p)
    return d


def proposal(t):
    z=combine(t);a,b=split_times(z);sel=np.flatnonzero(a|b)
    new=subset_(z,sel)
    cutoff=int(prior(t,TRAIN)['times'].min())
    assert max(new['end'])<cutoff and z['end'][a].max()<z['times'][b].min()
    f=features(t,new,cutoff)
    assert f['through'].max()<cutoff
    factors=[association(f['prob'][i],f['y'][i],f['v'][i])for i in (a[sel],b[sel])]
    counts=np.isfinite(f['gain']).sum(0)
    skill=score(f['gain'])
    return dict(corr=np.stack(factors),n=counts,skill=skill,ids=new['ids'],
          early=f['v'],time=f['time'],when=f['through'],end=f['end'],prob=f['prob'],
          issued=f['pooled'],size=f['observed'],through=max(f['through'].max(),f['end'].max()),
          before=cutoff,cols=np.array([a[sel],b[sel]]))


def file(t):return DATA/(t+'.npz')


@lru_cache(1)
def prepare_history():
    tic=monotonic();settings=scheme()
    if not PLANS.exists():
        assert not (OUT/'frozen.json').exists()
        indexes={};stats=[]
        for t in TASKS:
            if t not in eligible():continue
            q=HIST/(t+'.json')
            if not q.exists():
                u=proposal(t)
                write_file(file(t),u)
                record=dict(task=t,early=len(u['ids']),released=int((u['n']>=K).sum()),
                    positive=int(((u['n']>=K)&(u['skill']>0)).sum()),through=int(u['through']),before=int(u['before']))
                publish(q,dict(cfg=settings,row=record,hash=sha(file(t))))
            d=read(q);assert d['cfg']==settings and d['hash']==sha(file(t))
            indexes[t]=sha(q);stats.append(d['row'])
            print(utc(),d['row'],flush=True)
        publish(PLANS,dict(cfg=settings,files=indexes,rows=table(PLANS.with_suffix('.csv'),stats),
            seconds=monotonic()-tic,utc=utc()))
    item=read(PLANS)
    assert settings==item['cfg']and sha(PLANS.with_suffix('.csv'))==item['rows']
    return item


@lru_cache(6)
def memory(t):
    q=HIST/(t+'.json')
    assert sha(q)==prepare_history()['files'][t]and read(q)['hash']==sha(file(t))
    with np.load(file(t),allow_pickle=False)as d:return dict(d)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('audit','learn'))
    action=p.parse_args().stage
    (diagnose if action=='audit'else prepare_history)()
