"""Measure reactions without lookahead; keep paired freshness and vendor variants on the same cutoffs."""
from value_quotecheck import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,cuts,datetime,UTC,PLACE,CACHE_,
    PROXIES,OTHER,write_file,DELAY,CLOCKS,record,bars,take,input_path,prefix,limits,OFFSET,LAG,H,
    aligned,previous,LINK,NOTE,FRESH,setup,stage_times,metric,METRICS,PUBLIC,SCALE)
from value_quotetime import VALID
import value_quoteminute,value_quotecheck,value_quotetime

STEP=60
REFERENCE=PLACE/'panel'
PRIVATE=CACHE_/'panel'
SNAPSHOT=REFERENCE/'closed.json'
NORMAL='recent'
OLDER='delayed'
OLD='yesterday'
REPLICA='second'
GROUPS=(NORMAL,OLDER,OLD,REPLICA)
LAGS={NORMAL:0,OLDER:H,OLD:DAY,REPLICA:0}
WINDOWS=(1,6,12,0)
COUNTERPARTS=dict(zip(PROXIES[:2],OTHER,strict=True))
RATIO=1/2
METHOD='first and last midpoint, five minute steps, within minute extremes and spreads'
FRACTION=10000


def visible(cut,bar,treatment):
    when=cut-LAGS[treatment]-DELAY
    # All timestamps here denote the end of a completed bar. The delay comparison is strict.
    j=np.searchsorted(bar['end'],when,side='left')-1
    if j<0 or when*1000-int(bar['last_ms'][j])>FRESH*1000:return
    assert bar['end'][j]<when and bar['last_ms'][j]<when*1000
    return int(j)


def sample(bar,cut,arm):
    out=np.full((len(WINDOWS),len(METRICS)),np.nan)
    costs=np.zeros(len(WINDOWS),np.int64)
    last=visible(cut,bar,arm)
    if last is None:return out,costs,0
    close=cut-LAGS[arm]-DELAY-STEP
    limit=bar['end'][last]
    stamp=bar['last_ms'][last]
    for slot,hours in enumerate(WINDOWS):
        if hours:
            base=close-hours*H
        else:
            base=close//DAY*DAY+6*H
            if base>=close:base-=DAY
        n=int((close-base)//STEP)
        if n<5:continue
        j=int(np.searchsorted(bar['end'],base,side='right'))-1
        if j<0 or last<=j or base*1000-bar['last_ms'][j]>FRESH*1000:continue
        i=np.searchsorted(bar['end'],base,side='right')
        r=slice(i,last+1)
        if last+1-i<n*RATIO:continue
        costs[slot]=bar['count'][r].sum()+bar['count'][j]
        grid=base+np.arange(0,n+1,5)*STEP
        idx=bar['end'].searchsorted(grid,side='right')-1
        ok=(grid-bar['end'][idx])<=5*STEP
        z=bar['last'][idx]
        returns=np.diff(np.log(z))[ok[1:]&ok[:-1]]
        mid=bar['last'][r]
        spread=FRACTION*(bar['ask'][r]-bar['bid'][r])/mid
        out[slot]=[SCALE*np.log(bar['last'][last]/bar['last'][j]),SCALE*np.linalg.norm(returns),
           SCALE*np.log(np.max(bar['high'][r])/np.min(bar['low'][r])),np.median(spread),np.max(spread),
           bar['count'][r].sum()/n]
    assert limit<=close and int(stamp)<int(cut-DELAY-LAGS[arm])*1000
    return out,costs,int(stamp)if costs.sum()else 0


def name(s):return REFERENCE/(s+'.json'),PRIVATE/(s+'.npz')


def config():
    return dict(module=sha(Path(__file__)),earlier=sha(VALID),seed=SEED,
           records={v:sha(record(v))for v in PROXIES+OTHER},
           markets=PUBLIC,variants=dict(COUNTERPARTS),metrics=METRICS,order=list(METRICS),
           active=list(WINDOWS),release=DELAY,fresh=FRESH,age=LAGS,fraction=RATIO,
           origin=sha(SETUP),dep=[sha(Path(m.__file__))for m in (value_quoteminute,value_quotecheck,value_quotetime)])


def produce():
    tic=monotonic();cfg=config()
    if not SNAPSHOT.exists():
        t=cuts()
        rows=[];files={}
        for s in PROXIES+OTHER:
            f,p=name(s)
            if not f.exists():
                k=bars(s);v=dict(times=t);log=[]
                for u in ((REPLICA,)if s in OTHER else GROUPS[:-1]):
                    x,c,ms=map(np.stack,zip(*(sample(k,int(r),u)for r in t)))
                    assert ((ms>0)==(c.sum(1)>0)).all()
                    assert np.array_equal(c>0,np.isfinite(x).all(-1))
                    assert np.all(ms[ms>0]<(t[ms>0]-LAGS[u]-DELAY)*1000)
                    v[u]=x;v[u+'_cost']=c;v[u+'_time']=ms
                    for j,w in enumerate(WINDOWS):
                        log.append(dict(symbol=s,arm=u,span=w,observed=int(np.count_nonzero(c[:,j]))))
                write_file(p,v)
                publish(f,dict(cfg=cfg,file=sha(p),items=log))
            d=read(f);assert d['cfg']==cfg and d['file']==sha(p)
            rows+=d['items'];files[s]=sha(f)
            print(s,round(monotonic()-tic,1),flush=True)
        publish(SNAPSHOT,dict(cfg=cfg,files=files,summary=table(SNAPSHOT.with_suffix('.csv'),rows),
                  utc=utc(),seconds=monotonic()-tic))
    assert read(SNAPSHOT)['cfg']==cfg


@lru_cache(7)
def stored(s):
    q=read(SNAPSHOT);f,p=name(s)
    assert q['cfg']==config()and q['files'][s]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as h:
        d=dict(h)
    np.testing.assert_array_equal(d['times'],cuts())
    return d


def panel(times,arm=NORMAL):
    i=np.searchsorted(cuts(),times)
    np.testing.assert_equal(cuts()[i],times)
    v=[];stamp=[];cost=[]
    for s in PROXIES:
        code=COUNTERPARTS.get(s,s)if arm==REPLICA else s
        u=NORMAL if arm==REPLICA and code==s else arm
        d=stored(code)
        v.append(d[u][i]);stamp.append(d[u+'_time'][i]);cost.append(d[u+'_cost'][i])
    return dict(x=np.stack(v,1),ms=np.stack(stamp,1),ticks=np.stack(cost,1))


if __name__=='__main__':produce()
