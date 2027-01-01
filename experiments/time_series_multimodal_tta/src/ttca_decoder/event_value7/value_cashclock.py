"""Cash-index clock audit on daily and minute data from 2019; no forecasting labels enter the audit."""
from value_data import (OUT,CACHE,SEED,SEEDS,SPEC,TASKS,SETUP,np,Path,read,sha,digest,monotonic,
                      utc,publish,save_npz,table,ArgumentParser,DAY,lru_cache,Counter,defaultdict,data)
from value_sources import save
from value_tickbook import timeline
from value_barview import open_ as us_open
from value_tapetime import LOCAL_ZONE
from datetime import datetime,timezone,timedelta
from urllib.parse import urlparse
from fcntl import flock,LOCK_EX,LOCK_NB
import hashlib,time,re,json,os,requests

from value_crossmarket import HOST,UNIT,call
import value_crossmarket,tempfile,io,csv
from value_cashsource import (STORE,AREA,DATASET,REVISION,ITEM,FILE,SCALE,SIGNED,VENDOR,DAILY,TARGET,reference,validate)
from value_marketclock import BEGIN,MINUTE,REPORT,LAG,OFFSETS,minutes,prices,permit,PRIMARY as SPY
from value_dailychain import market_clocks,HORIZON
from value_fundindex import WINDOW,METRICS,SIZES,axis,fill,values,archive
from zoneinfo import ZoneInfo
import value_fundindex,value_marketclock,value_cashsource
import pandas as pd

CENTRAL='America/Chicago'
CLOSE_TEST='2020-01-01'
OFFICIAL='SP500'
INDEX='SPX'
ALLOWED=('return','range','volatility','location')
FIELDS=('open','high','low','close')
LOG=AREA/'audit.json'
PRIVATE=STORE/'parsed.npz'
VINTAGE=AREA/'bars.json'
TAPE=STORE/'bars.npz'
# Require cash level agreement, a positive relationship with the traded peer, and a zero-lag peak.
LEVEL_BP=10.
CORRELATION=.7
MIN_SESSION=200
EARLIEST='2019-01-01'
RETURNS=5
REPORTING=60


def read_table(end):
    assert read(SIGNED)['spec']==validate()
    local=ZoneInfo(CENTRAL)
    day=datetime.fromtimestamp(int(end),timezone.utc).strftime('%Y-%m-%d')
    frames=[]
    # Do not transform or expose prices from outside the archive period of the original training split.
    with FILE.open('rb')as src:
        for frame in pd.read_csv(src,chunksize=50000,dtype=str,keep_default_na=False):
            assert frame.columns.tolist()==['datetime',*FIELDS]
            d=frame.datetime.str.slice(0,10)
            frame=frame.loc[(d>=EARLIEST)&(d<=day)].copy()
            if not frame.empty:frames.append(frame)
    d=pd.concat(frames,ignore_index=True)
    stamp=pd.to_datetime(d.datetime,format='%Y-%m-%d %H:%M:%S',errors='raise')
    stamps=stamp.dt.tz_localize(CENTRAL,ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC')
    t=(stamps-pd.Timestamp('1970-01-01',tz='UTC')).dt.total_seconds().to_numpy().astype('i8')
    mask=t+LAG<end
    x=d.loc[mask,list(FIELDS)].to_numpy(dtype=float)
    t=t[mask];assert (t>=BEGIN).all()and (t%60==0).all()
    order=np.argsort(t,kind='stable');t=t[order];x=x[order]
    category=unique_rows(t,x)
    ok=np.logical_and.reduce(list(category.values()))
    assert np.all(np.diff(t[ok])>0)
    return dict(start=t[ok],released=t[ok]+LAG,price=x[ok]),dict(n=len(t),valid=int(ok.sum()),
        **{k:int((~q).sum())for k,q in category.items()})


def unique_rows(t,x):
    return dict(repeated=~pd.Index(t).duplicated(keep=False),
          bad_value=np.isfinite(x).all(1)&(x>0).all(1),
          bad_bar=(x[:,2]<=x.min(1))&(x[:,1]>=x.max(1)))


def level_qc(d):
    times=d['start'];x=d['price'][:,3]
    ref=reference(SCALE.read_bytes())
    end=int(datetime.fromisoformat(CLOSE_TEST).replace(tzinfo=timezone.utc).timestamp())
    assert end<=1577836800
    t=times[times<end]
    idx=pd.to_datetime(t,unit='s',utc=True).tz_convert(CENTRAL)
    date=idx.strftime('%Y-%m-%d')
    closes=pd.Series(x[:len(t)],index=date).groupby(level=0).last()
    matched=closes.index.intersection(sorted(ref))
    ratio=closes[matched].to_numpy()/np.array([ref[k]for k in matched])
    bp=1.e4*np.abs(np.log(ratio))
    return dict(observed=len(closes),reference=len(ref),matched=len(matched),
        median_bp=float(np.median(bp)),p95_bp=float(np.quantile(bp,.95)),rounded=int((bp<.1).sum()))


def intraday(d):
    peer=minutes(SPY)
    end=int(datetime.fromisoformat(CLOSE_TEST).replace(tzinfo=timezone.utc).timestamp())
    t=d['start']+MINUTE
    t=t[t<end]
    stamp=pd.to_datetime(t,unit='s',utc=True).tz_convert(LOCAL_ZONE)
    m=stamp.hour*60+stamp.minute
    use=(m>=625)&(m<=885)&(stamp.weekday<5)
    dst=(t//60-m)%1440==240
    rows=[]
    for summer in (False,True):
        w=t[use&(dst==summer)]
        def changes(data_,a):return np.log(prices(data_,a)/prices(data_,a-RETURNS*MINUTE))
        matrices=np.vstack([changes(d,w),*[changes(peer,w+offset)for offset in OFFSETS]])
        # The same finite minute endpoints are used in every lag comparison within the season.
        ok=np.isfinite(matrices).all(axis=0)
        assert ok.sum()>0
        aligned=matrices[:,ok]
        for j,offset in enumerate(OFFSETS):
            a,b=aligned[0],aligned[j+1]
            rows.append(dict(summer=summer,offset=offset,n=int(ok.sum()),rho=float(np.corrcoef(a,b)[0,1]),
                median_bp=1.e4*float(np.median(np.abs(a-b)))))
    return rows


def pass_(days,minutes_):
    if days['matched']<MIN_SESSION or days['p95_bp']>LEVEL_BP:return False
    for dst in (False,True):
        rows=[x for x in minutes_ if x['summer']==dst]
        assert {x['offset']for x in rows}==set(OFFSETS)
        best=max(rows,key=lambda x:x['rho'])
        if best['offset']!=0 or not best['rho']>CORRELATION:return False
    return True


def spec():
    return dict(data=sha(SIGNED),script=sha(Path(__file__)),peer=permit(),reference=sha(SCALE),
       lag=list(OFFSETS),season=CENTRAL,start=EARLIEST,last=CLOSE_TEST,end=int(timeline().max()),extra=LAG,
       seed=SEED,seeds=list(SEEDS),floor=CORRELATION,error=LEVEL_BP,sessions=MIN_SESSION,period=RETURNS,
       clock=sha(Path(value_marketclock.__file__)),context=sha(SETUP))


def output(f,x):
    if not f.exists():save_npz(f,**x)
    else:
        with np.load(f,allow_pickle=False)as source:
            assert set(x)==set(source.files)
            for k,u in x.items():np.testing.assert_array_equal(source[k],u)


def audit():
    tic=monotonic();cfg=spec()
    if LOG.exists():
        a=read(LOG);assert a['spec']==cfg and a['private']==sha(PRIVATE)
        return
    d,n=read_table(cfg['end'])
    levels=level_qc(d);rows=intraday(d)
    output(PRIVATE,d)
    ok=pass_(levels,rows)
    publish(LOG,dict(spec=cfg,levels=levels,rows=table(LOG.with_suffix('.csv'),rows),verified=ok,counts=n,
             private=sha(PRIVATE),utc=utc(),seconds=monotonic()-tic))
    print(utc(),n,levels,ok)
    for v in (False,True):print(v,[(r['offset'],round(r['rho'],4))for r in rows if r['summer']==v])


def clear():
    a=read(LOG)
    assert a['spec']==spec()and a['private']==sha(PRIVATE)and a['rows']==sha(LOG.with_suffix('.csv'))
    if not a['verified']:raise ValueError('Index level or clock check not passed')
    return dict(verification=sha(LOG),source=sha(Path(value_fundindex.__file__)),columns=list(ALLOWED),
             program=sha(Path(__file__)),latency=REPORT,horizon=HORIZON,seed=SEED,seeds=list(SEEDS))


def compile_():
    tic=monotonic();cfg=clear()
    if VINTAGE.exists():assert read(VINTAGE)['spec']==cfg and read(VINTAGE)['file']==sha(TAPE);return
    events=market_clocks();stamp,ok=axis(events)
    np.testing.assert_array_equal(events,archive()['times'])
    with np.load(PRIVATE,allow_pickle=False)as q:data_=dict(q)
    v=fill(data_,stamp,ok,INDEX)
    assert v.shape==(*stamp.shape,4)
    n=np.isfinite(v[:,:,0])
    assert not np.any(n&~ok)and np.all(stamp[n]+LAG<np.broadcast_to(events[:,None],stamp.shape)[n])
    output(TAPE,dict(times=events,stamp=stamp,ok=ok,x=v))
    publish(VINTAGE,dict(spec=cfg,file=sha(TAPE),count=int(n.sum()),n=len(n),any=int(n.any(1).sum()),
            recent=int(n[:,-5:].any(1).sum()),utc=utc(),seconds=monotonic()-tic))
    print(utc(),len(n),int(n.sum()),int(n[:,-5:].any(1).sum()))


@lru_cache(1)
def cash():
    v=read(VINTAGE);assert v['spec']==clear()and v['file']==sha(TAPE)
    with np.load(TAPE,allow_pickle=False)as g:return dict(g)


@lru_cache(200)
def metric(which,duration=0,extra=0):
    assert which in ALLOWED and extra in (0,60)
    assert duration==0 or 2<=duration<=WINDOW
    d=cash();length=WINDOW-extra
    j=slice(max(0,length-(duration or length)),length)
    keep=d['ok'][:,j].copy()
    if duration:keep&=(keep.sum(1)==duration)[:,None]
    fields=d['x'][:,j]
    qty=np.full((*keep.shape,1),np.nan)
    result,n,start,end=values(np.concatenate([fields,qty],axis=-1),keep,which)
    stamp=d['stamp'][:,j];rows=np.arange(len(n))
    at=stamp[rows,end]+LAG
    assert np.all(at<d['times']-extra*MINUTE)
    return dict(time=d['times'],value=result,started=np.where(n>0,stamp[rows,start],0),
            at=np.where(n>0,at,0),count=n)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('operation',choices=('audit','prepare'))
    if p.parse_args().operation=='audit':audit()
    else:compile_()
