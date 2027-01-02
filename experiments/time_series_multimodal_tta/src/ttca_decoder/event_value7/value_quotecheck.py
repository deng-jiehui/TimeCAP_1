"""Test overlap between old and new market records using synchronized, past-only quotes."""
from value_quoteminute import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,cuts,datetime,UTC,ZipFile,
    PLACE,CACHE_,SYMBOLS,PROXIES,OTHER,HEADER,START,bounds,periods,file,address,mark,inventory,
    write_file,DELAY,CLOCKS,record,bars,take)
from value_data import input_path,prefix,limits
from value_tickbook import OFFSET,LAG,H,aligned,file as previous
import value_tickbook,value_quoteminute

LINK={'JP225m':'JPXJPY','US500m':'SPXUSD','USOILm':'WTIUSD','DE30m':'GRXEUR'}
HOURS=(1,6,12)
NOTE=PLACE/'overlap.json'
PUBLIC={
    'JP225m':'Japan Nikkei 225',
    'US500m':'United States S&P 500',
    'USOILm':'West Texas Intermediate oil',
    'DE30m':'Germany DAX',
    'HK50m':'Hong Kong Hang Seng'}
METRICS={'net':'log midpoint return in percent','vol':'realized log volatility in percent',
    'range':'log range in percent','spread':'median relative bid ask spread in basis points',
    'stress':'widest relative bid ask spread in basis points','updates':'quote records per minute'}
SCALE=100
FRESH=15*60


def stage_times():
    parts=[]
    for t in TASKS:
        k=limits(t)[0]
        z=data(t);parts.append(z['times'][:k][z['source'][:k]!='support'])
    return np.unique(np.concatenate(parts))


def metric(u,v):
    both=np.isfinite(u)&np.isfinite(v)
    a=u[both];b=v[both]
    return dict(valid=len(a),correlation=float(np.corrcoef(a,b)[0,1])if len(a)>=2 else 0.,
        med_abs_bps=float(np.median(np.abs(a-b))*100)if len(a)else 0.)


def synchronized(a,t,s):
    # Preceding point in the original five-minute cache, ending 6 minutes before forecast.
    # New bar ending at that same minute also has strictly more than 5 min of delay.
    points=t[:,None]-np.r_[0,np.array(HOURS)*H]
    idx=np.array([np.flatnonzero(OFFSET==k)[0]for k in -np.r_[0,np.array(HOURS)*H]-300])
    old,when=aligned(s,t)
    price=old[:,idx];st=when[:,idx]
    assert np.all(st<=points-300-LAG)
    value,ms=take(a,points,DELAY,FRESH)
    assert np.all(ms[ms>0]<(points[ms>0]-DELAY)*1000)
    def rate(x):
        m=np.where(x>0,x,np.nan)
        return 100*np.log(m[:,:1]/m[:,1:])
    return [dict(hours=h,**metric(left,right))
       for h,left,right in zip(HOURS,rate(price).T,rate(value).T,strict=True)]


def close_check(t):
    # The cash book is metadata of the public instruments; no supervised target enters here.
    n=limits(t)[0];r=data(t)['times'][:n]
    x=prefix(input_path(t),'x',n).reshape(n,20,9)[:,-1]
    items=[]
    for sym,j in [('JP225m',2),('US500m',0)]:
        h=bars(sym)
        for offset in [0,2,4,5,6,7,9,12,15,16,19,20,21,-1]:
            points=r if offset<0 else r//DAY*DAY+offset*H
            # Historical clock alignment only. Do not feed these prices to the forecaster.
            z,stamp=take(h,points+1,0,1800)
            ok=(points<=r)&(z>0)&(stamp>0)
            a=100*np.diff(np.log(np.where(ok,z,np.nan)))
            b=100*np.diff(np.log(x[:,j].astype(float)))
            items.append(dict(symbol=sym,hour=offset,**metric(a,b)))
    return items


def setup():
    return dict(code=sha(Path(__file__)),seed=SEED,instruments=PUBLIC,related=LINK,
         tape={s:sha(record(s))for s in PROXIES},old={s:sha(previous(s))for s in LINK.values()},
         dependencies=[sha(Path(v.__file__))for v in (value_quoteminute,value_tickbook)],
         selection='strictly first 60 percent, earlier inputs alone',times=digest(stage_times().tolist()))


def check():
    tic=monotonic();cfg=setup()
    if not NOTE.exists():
        ts=stage_times()
        synced=[];sample=[]
        for symbol in PROXIES:
            a=bars(symbol)
            price,stamp=take(a,ts,DELAY,FRESH)
            sample.append(dict(instrument=symbol,count=int((price>0).sum()),distinct=int(len(np.unique(stamp[stamp>0])))))
            if symbol in LINK:
                results=synchronized(a,ts,LINK[symbol])
                synced.extend([dict(instrument=symbol,**x)for x in results])
        cash=close_check(TASKS[3])
        targets={k:table(PLACE/(k+'.csv'),m)for k,m in
                [('synchronized',synced),('comparison',cash),('support',sample)]}
        publish(NOTE,dict(cfg=cfg,counts=targets,items=synced,utc=utc(),seconds=monotonic()-tic))
    a=read(NOTE);assert a['cfg']==cfg
    for k,h in a['counts'].items():assert h==sha(PLACE/(k+'.csv'))
    print([s for s in a['items']if s['hours']==6])


if __name__=='__main__':check()
