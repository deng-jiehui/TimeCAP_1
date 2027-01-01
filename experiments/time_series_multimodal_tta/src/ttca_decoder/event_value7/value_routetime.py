"""Finish the offline diagnostic in a segment with repeated information times."""
from value_routes import (HOME,SEED,SEEDS,OUT,Path,np,table,read,sha,monotonic,utc,ArgumentParser,EPS,
               training,forecasts,TASKS,metrics,posterior,informative,HORIZON,COLD,WEIGHT,KINDS,
               defaultdict,publish,probe,quantile,value_swap)
import value_routes


def asof(p,u,time,span=HORIZON,minimum=COLD):
    assert np.all(np.diff(time)>=0)
    out=quantile(p,p,u,span,minimum)
    for i in np.flatnonzero(np.r_[False,np.diff(time)==0]):
        # Do not use other forecasts made at this instant. Use only one's own and previous releases.
        e=int(time.searchsorted(time[i]))
        take=np.r_[max(0,e-span+1):e,i]
        out[:,i]=quantile(p[:,take],p[:,take],u[:,take],span,minimum)[:,-1]
    return out


def diagnose(t):
    z,readings=forecasts(t,'cal')
    p=z['p']
    out={'fixed':p}
    for name in KINDS:
        q=asof(p,readings[name],z['times'])
        out['rank_'+name]=q
        out['half_'+name]=p+WEIGHT*(q-p)
        if name=='regular':continue
        v=(p+WEIGHT*(q-out['rank_regular'])).clip(0.,1.)
        out['residual_'+name]=v/v.sum(2,keepdims=True)
    return z,out


def run():
    dest=HOME/'cal.json';tic=monotonic()
    cfg=dict(reader=sha(probe('cal')),fit=sha(HOME/'fit.json'),preflight=sha(value_swap.STAMP),
             seed=SEED,seeds=list(SEEDS),basis=sha(Path(value_routes.__file__)),code=sha(Path(__file__)))
    if dest.exists():
        d=read(dest);assert d['cfg']==cfg and d['rows']==sha(dest.with_suffix('.csv'))
        return
    assert not (OUT/'frozen.json').exists()
    rows=[];summary=defaultdict(list)
    for t in TASKS:
        z,results=diagnose(t)
        y=training(t)[z['ix']]
        for name,q in results.items():
            if t not in informative():q=z['p']
            report=metrics(z,y,posterior(z,q),q)
            rows.append(dict(task=t,method=name,n=len(y),ties=int(np.sum(np.diff(z['times'])==0)),**report))
            summary[name].append([report[k]for k in ('macro_f1','auroc','brier')])
    for m,d in summary.items():
        print(m,*np.round(np.mean(d,axis=0)*100,3),np.round(np.array(d)[:5,0]*100,2))
    publish(dest,dict(cfg=cfg,rows=table(dest.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':ArgumentParser().parse_args();run()
