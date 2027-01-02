"""Calibrate the clocks without labels, separately for futures and funds. Never expose a settlement proxy."""
from value_industryfiles import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    requests,time,re,DATASET,REVISION,SOURCE,NAMES,FUTURES,ASSETS,ARCHIVE,AREA,STAMP,file,verify)
from value_marketclock import (ticks,BASEBOOK,QUOTES,timeline,MINUTE,HOUR,AUDIT_END,OFFSETS,BEGIN,
            REPORT,LAG,PRICE,pa,pq,pd,LOCAL_ZONE)
from value_fundindex import VERSION,archive as series,HORIZON,fill,axis
from value_incrementbook import write_file
from unittest.mock import patch
import value_marketclock as clocks
import value_industryfiles,value_fundindex

MARK=AREA/'alignment.json'
RAW=ARCHIVE/'sessions'
CLOCKS=AREA/'sessions'
MAX_SHIFT=60


def bounds(end,key):
    assert end<=int(timeline().max())
    p=file(key)
    limits=[('ts','>=',datetime.fromtimestamp(BEGIN,UTC)),('ts','<',datetime.fromtimestamp(int(end)-LAG,UTC))]
    stamp=pq.ParquetFile(p).schema_arrow.field('ts').type
    assert pa.types.is_timestamp(stamp)and stamp.tz=='UTC'
    return p,limits


def normalize(d,offset):
    # Shift applies to the bar origin only. Keep a delay measured from the later of the two clocks.
    assert offset in (0,-MAX_SHIFT)
    return dict(d,start=d['start']+offset)


def infer(rows):
    if not rows:return None
    choices=[]
    for dst in (False,True):
        u=[r for r in rows if r['dst']==dst]
        if set(r['lag']for r in u)!=set(OFFSETS):return None
        best=max(u,key=lambda r:r['rho'])
        if not np.isfinite(best['rho'])or best['lag']not in (0,-MAX_SHIFT):return None
        choices.append(best['lag'])
    return choices[0]if len(set(choices))==1 else None


def config():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),list=sha(STAMP),
       market=sha(VERSION),reference=sha(BASEBOOK/'complete.json'),end=AUDIT_END,horizon=HORIZON,
       delivery=LAG,offsets=list(OFFSETS),modules=[sha(Path(m.__file__))for m in
           (value_industryfiles,clocks,value_fundindex)])


def inspect(k,events):
    with patch.object(clocks,'restrictions',bounds):
        d,stats=clocks.fetch(int(events.max()),k)
    # Use only the period for clock calibration for which a second archive exists.
    with patch.object(clocks,'minutes',lambda name:d):
        rows=clocks.check(k)if k in QUOTES else []
    u=infer(rows)
    if k in QUOTES and u is None:raise ValueError('unverified or drifting clock '+k)
    if k in NAMES and u not in (0,None):raise ValueError('unexpected ETF shift '+k)
    delta=0 if u is None else u
    stamps,ok=axis(events)
    assert np.all(stamps+LAG-delta<events[:,None])
    fixed=normalize(d,delta)
    x=fill(fixed,stamps,ok,k)
    complete=np.isfinite(x).all(2)
    assert not np.any(complete&~ok)
    end=complete[:,-5:].any(axis=1)
    details=dict(asset=k,group='sector'if k in NAMES else 'continuous',aligned=u is not None,
          seconds=delta,n=len(events),eligible=int(ok.sum()),active=int(complete.sum()),recent=int(end.sum()),
          recent_before_2021=int(end[events<AUDIT_END].sum()),**stats)
    return dict(times=events,stamp=stamps,valid=ok,x=x),rows,details


def path(k):return RAW/(k+'.npz')


def run():
    tic=monotonic();cfg=config()
    if MARK.exists():confirmed();return
    verify()
    events=series()['times'];receipts={};rows=[];summary=[]
    for k in ASSETS:
        r=CLOCKS/(k+'.json')
        if not r.exists():
            x,times,a=inspect(k,events)
            write_file(path(k),x)
            publish(r,dict(spec=cfg,hash=sha(path(k)),lags=times,summary=a))
        m=read(r)
        assert m['spec']==cfg and sha(path(k))==m['hash']
        receipts[k]=sha(r);rows+=m['lags'];summary.append(m['summary'])
        print(utc(),k,m['summary']['seconds'],m['summary']['recent'],round(monotonic()-tic,1),flush=True)
    assert all(r['seconds']==0 for r in summary if r['asset']in NAMES)
    publish(MARK,dict(spec=cfg,summary=table(MARK.with_suffix('.csv'),summary),files=receipts,
              checks=table(AREA/'shifts.csv',rows),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def confirmed():
    m=read(MARK)
    assert m['spec']==config()and m['summary']==sha(MARK.with_suffix('.csv'))and m['checks']==sha(AREA/'shifts.csv')
    return m


@lru_cache(13)
def bars(k):
    f=CLOCKS/(k+'.json')
    assert confirmed()['files'][k]==sha(f)and read(f)['hash']==sha(path(k))
    with np.load(path(k),allow_pickle=False)as r:return dict(r)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
