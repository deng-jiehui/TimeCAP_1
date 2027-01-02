"""Intraday slices answering open questions about the start, dispersion, and leadership.
All outputs are retrospective research measurements with a visibility buffer, not trading signals.
"""
from value_industryclock import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    re,NAMES,FUTURES,ASSETS,LAG,HORIZON,HOUR,MINUTE,bars,series,VERSION,MARK,write_file,
    bounds,clocks,patch,confirmed,fill,verify)
from value_fundindex import us_open,ASSETS as FUNDS
from value_eventjoin import (GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get)
from value_eventrows import signal,ROLL
import value_industryclock,value_eventjoin,value_eventrows,value_fundindex

ZONE=ROOM/'measure'
KEEP=REPO/'measure'
FACT=ZONE/'hours.json'
MARKET_DATA=KEEP/'hours.npz'
SPAN=60
PEER='SPY'
METRICS=('move','range','volume','activity')
CUTS=('pre','first','last')
INTRO={'pre':'60 minutes preceding US cash open',
       'first':'first 60 regular US minutes',
       'last':'last visible 60 regular US minutes, ending 20 minutes before close'}
DESC={'move':'close minus open','range':'high minus low','volume':'log one plus total contracts or shares',
      'activity':'log volume minus its median in previous twenty matching sessions'}
EXTRA={'width':'root mean square deviation about sector mean',
       'breadth':'fraction of sector funds with positive move',
       'winning':'fraction beating SPY',
       'gap':'mean absolute distance to SPY',
       'slope':'equal sector mean minus SPY',
       'momentum':'mean move','spread':'largest minus smallest move'}
PARTIAL=5
ALL=tuple((*NAMES,PEER))


def range_table(x):
    """Include only sufficiently observed windows, preserving all missing indicators."""
    assert x.ndim==3 and x.shape[1:]==(SPAN,5)
    o,h,l,c,v=x.transpose(2,0,1)
    obs=np.isfinite(x).all(-1)
    n=obs.sum(1)
    first=obs.argmax(1)
    last=SPAN-1-obs[:,::-1].argmax(1)
    valid=(n*2>=SPAN)&(first<PARTIAL)&(last>=SPAN-PARTIAL)
    row=np.arange(len(x))
    sides=np.column_stack([o[row,first],c[row,last],np.where(obs,l,np.inf).min(1),
          np.where(obs,h,-np.inf).max(1),np.where(obs,v,0.).sum(1)])
    return np.where(valid[:,None],sides,np.nan),n


def extract(x,future):
    v,n=range_table(x)
    o,c,l,h,size=v.T
    def delta(a,b):
        if future:return b-a
        return 100*np.log(b/a)
    size=np.log1p(size)
    return np.column_stack([delta(o,c),delta(l,h),size,signal(size,ROLL)]),n


def opening(events):
    origin=np.array([us_open(x//DAY)for x in events])
    stamps=origin[:,None]+np.arange(-SPAN,0)*MINUTE
    assert np.all(stamps+LAG+max(CLOCKS)<events[:,None])
    return origin,stamps


def outside(name,events,stamp):
    assert name in FUTURES and stamp.shape==(len(events),SPAN)
    with patch.object(clocks,'restrictions',bounds):
        d,_=clocks.fetch(int(events.max()),name)
    confirmed()
    from value_industryclock import CLOCKS as RECEIPTS
    record=read(RECEIPTS/(name+'.json'))['summary']
    assert record['aligned']and record['seconds']==0
    return fill(d,stamp,np.ones_like(stamp,bool),name)


def windows(d,origin,lag):
    n=len(origin)
    ix=np.arange(SPAN)[None]+np.argmax(d['ok'],axis=1)[:,None]
    last=np.broadcast_to(np.arange(-SPAN,0)[None]-lag//MINUTE,ix.shape)
    rows=np.arange(n)[:,None]
    assert np.array_equal(d['stamp'][rows,ix][:,0],origin)
    assert last.min()>=-d['ok'].shape[1]and d['ok'][rows,ix].all()and d['ok'][rows,last].all()
    assert np.all(ix[:,-1]<last[:,0]+d['ok'].shape[1])
    for j in (ix,last):
        assert np.all(np.diff(d['stamp'][rows,j],axis=1)==MINUTE)
        assert (d['stamp'][rows,j][:,-1]+lag+LAG<d['times']).all()
    return ix,last


def compare(x,benchmark):
    """All panel contrasts require the very same set. No survivor replacement."""
    assert x.shape==(len(benchmark),len(NAMES))
    yes=np.isfinite(benchmark)&np.isfinite(x).all(1)
    result=dict(width=x.std(1),breadth=np.mean(x>0.,axis=1),winning=np.mean(x>benchmark[:,None],axis=1),
        gap=np.abs(x-benchmark[:,None]).mean(1),slope=x.mean(1)-benchmark,
        momentum=x.mean(1),spread=x.max(1)-x.min(1))
    return {k:np.where(yes,v,np.nan)for k,v in result.items()}


def quote(name,d):
    if name==PEER:return d['x'][FUNDS.index(name)]
    u=bars(name)
    np.testing.assert_array_equal(u['valid'],d['ok'])
    np.testing.assert_array_equal(u['times'],d['times'])
    np.testing.assert_array_equal(u['stamp'],d['stamp'])
    return u['x']


def compute():
    d=series();times=d['times'];n=len(times);rows=np.arange(n)[:,None]
    origin,pre=opening(times)
    periods={lag:windows(d,origin,lag) for lag in CLOCKS}
    content=dict(times=times,opening=origin)
    details=[]
    for name in (*FUTURES,*ALL):
        x=quote(name,d)
        prior=outside(name,times,pre)if name in FUTURES else None
        for lag,(a,b)in periods.items():
            for key,s in zip(CUTS,(None,a,b)):
                if s is None and prior is None:continue
                stamps=pre if s is None else d['stamp'][rows,s]
                at=stamps[:,-1]+LAG+lag
                assert np.all(at<times)
                data=prior if s is None else x[rows,s]
                z,support=extract(data,name in FUTURES)
                label=f'{lag}_{key}_{name}'
                content.update({label:z,label+'_n':support,label+'_at':at})
                details.append(dict(asset=name,lag=lag,period=key,n=n,minutes=int(support.sum()),
                             available=int(np.isfinite(z[:,0]).sum()),baseline=int(np.isfinite(z[:,-1]).sum()),
                             buffer_min=int(np.min(times-at)//MINUTE)))
    return content,details


def config():
    return dict(script=sha(Path(__file__)),source=sha(MARK),fund=sha(VERSION),seed=SEED,seeds=list(SEEDS),
        modules=[sha(Path(a.__file__))for a in (value_industryclock,value_fundindex,clocks,value_eventrows,
            value_eventjoin)],periods=list(CLOCKS),span=SPAN,min_side=PARTIAL,metrics=list(METRICS))


def produce():
    start=monotonic()
    if not FACT.exists():
        verify()
        x,log=compute()
        write_file(MARKET_DATA,x)
        publish(FACT,dict(cfg=config(),summary=table(FACT.with_suffix('.csv'),log),cache=sha(MARKET_DATA),
            seconds=monotonic()-start,time=utc()))
    check=read(FACT)
    assert check['cfg']==config()and check['summary']==sha(FACT.with_suffix('.csv'))
    assert check['cache']==sha(MARKET_DATA)
    return check


@lru_cache(1)
def raw():
    assert FACT.exists()
    produce()
    with np.load(MARKET_DATA,allow_pickle=False)as d:return dict(d)


def panel(k,lag):
    assert lag in CLOCKS and k in MARKET
    q=raw();times=q['times']
    for key in (CUTS if k==CONTRACT else CUTS[1:]):
        label=f'{lag}_{key}_'
        at=q[label+next(iter(FUTURES if k==CONTRACT else NAMES))+'_at']
        assets=FUTURES if k==CONTRACT else NAMES
        for name in assets:np.testing.assert_array_equal(q[label+name+'_at'],at)
        yield key,at,{name:q[label+name]for name in (FUTURES if k==CONTRACT else ALL)}


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),produce()['seconds'])
