"""Diagnose vintages by clock alone. Do not retimestamp a cached quote or use a future quote for a decision."""
from value_quotecheck import (OUT,CACHE,TASKS,SEED,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,cuts,datetime,UTC,PLACE,CACHE_,
    np,PROXIES,OTHER,write_file,DELAY,CLOCKS,record,bars,take,input_path,prefix,limits,OFFSET,LAG,
    H,aligned,previous,LINK,NOTE,FRESH,setup,stage_times,metric)
from value_tickbook import PAUSE
from zoneinfo import ZoneInfo
import value_quotecheck,value_tickbook

READY=PLACE/'lag.json'
UTC_OFFSET='Europe/London'
PROBES=(-60,-5,0,5,60)
MIN=60
CAP=10*MIN
SHARE=20


def stamped(a,t,offset):
    # This is only for historical cross-correlation. Last bar is over an hour before a cutoff.
    p,ms=take(a,t+offset*MIN+1,0,CAP)
    return np.diff(np.log(np.where(p>0,p,np.nan)),axis=1)


def correlation(x,y):
    # Similarity of changes, not levels. No observations outside the shared support.
    assert x.shape==y.shape
    ok=np.isfinite(x)&np.isfinite(y)
    def center(a):
        z=np.where(ok,a,0.)
        return np.where(ok,z-z.sum(1,keepdims=True)/np.maximum(1,ok.sum(1,keepdims=True)),0.)
    a,b=center(x),center(y)
    denom=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    good=(ok.sum(1)>=SHARE)&(denom>0)
    return np.divide((a*b).sum(1),denom,out=np.full(len(ok),np.nan),where=good)


def shift(symbol,clock):
    t=np.asarray(clock)
    old,when=aligned(LINK[symbol],t)
    a=bars(symbol)
    ix=(OFFSET>=-8*H)&(OFFSET<-H)
    latest=t[:,None]+OFFSET[ix]-LAG-PAUSE
    assert np.all(latest+max(PROBES)*MIN+1<t[:,None])
    px=old[:,ix]
    assert np.all(when[:,ix]-PAUSE<=latest)
    dx=np.diff(np.log(px),axis=1)
    z=np.stack([correlation(dx,stamped(a,latest,k))for k in PROBES]).T
    for i,u in enumerate(t):
        if not np.isfinite(z[i]).any():continue
        j=int(np.nanargmax(z[i]));h=PROBES[j]
        zone=ZoneInfo(UTC_OFFSET);summer=datetime.fromtimestamp(int(u),zone).dst().total_seconds()
        yield dict(code=symbol,ts=int(u),lag=h,correlation=float(z[i,j]),n_lags=int(np.isfinite(z[i]).sum()),
           eu=int(summer>0),us=int(u%DAY==20*H),calendar=int(-summer==h))


def anchor(t=TASKS[3]):
    n=limits(t)[0]
    clock=data(t)['times'][:n]
    x=prefix(input_path(t),'x',n).reshape(n,20,9)[:,-1,0]
    q,_=aligned(LINK['US500m'],clock)
    assert PAUSE+LAG==DELAY+MIN
    h=bars('US500m')
    last,_=take(h,clock,DELAY,FRESH)
    back,_=take(h,clock-H,DELAY,FRESH)
    valid=(last>0)&(back>0)&(q[:,-1]>0)&np.isin(clock%DAY,[20*H,21*H])
    utc_off=np.array([datetime.fromtimestamp(int(u),ZoneInfo(UTC_OFFSET)).dst().total_seconds()for u in clock])
    out=[]
    for j in [0,1]:
        select=valid&((utc_off>0)==j)
        def score(a,b):
            return float(np.median(abs(1.e4*np.log(a[select]/b[select]))))
        out.append(dict(summer=j,n=int(select.sum()),cash_recent=score(last,x),cash_lagged=score(back,x),
                cash_legacy=score(q[:,-1],x),recent_legacy=score(q[:,-1],last),lagged_legacy=score(q[:,-1],back)))
    return out


def config():
    assert read(NOTE)['cfg']==setup()
    return dict(code=sha(Path(__file__)),before=sha(NOTE),seed=SEED,zone=UTC_OFFSET,
        minutes=list(PROBES),cap=CAP,minimum=SHARE,dep=[sha(Path(v.__file__))for v in (value_quotecheck,value_tickbook)])


def check():
    tic=monotonic();cfg=config()
    if not READY.exists():
        ts=stage_times();ts=ts[np.isin(ts%DAY,[20*H,21*H])]
        rows=[];location=[]
        for s in LINK:
            z=list(shift(s,ts))
            rows.extend(z)
            for label in [0,1]:
                a=[v for v in z if v['eu']==label]
                location.append(dict(symbol=s,summer=label,n=len(a),negative=sum(v['lag']<0 for v in a),
                  positive=sum(v['lag']>0 for v in a),eu=sum(v['calendar']for v in a),
                  us=sum(v['lag']==-v['us']*60 for v in a),correlation=float(np.median([v['correlation']for v in a]))))
        source=anchor()
        h={k:table(PLACE/(k+'.csv'),v)for k,v in [('regime',location),('cash',source),('changes',rows)]}
        publish(READY,dict(cfg=cfg,files=h,utc=utc(),seconds=monotonic()-tic))
    v=read(READY);assert v['cfg']==cfg
    for k,h in v['files'].items():assert h==sha(PLACE/(k+'.csv'))
    print(v['files'])


if __name__=='__main__':check()
