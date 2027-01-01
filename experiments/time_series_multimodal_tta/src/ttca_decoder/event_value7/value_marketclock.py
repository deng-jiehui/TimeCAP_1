"""Check UTC minute openings against a second time-stamped archive before aligning a single request."""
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
from value_crossmarket import (FUNDS,YEARS,DERIVATIVES,GROUPS,SERVICES,AREA,STORE,verify,file,
         marker as asset,REVISION as MARKET_VERSION)
from value_snaptime import verified as ticks,ARCHIVE as BASEBOOK,KEEP as QUOTES
from value_tapetime import load_ as series
import value_crossmarket,value_snaptime
import pyarrow as pa,pyarrow.parquet as pq
import pandas as pd
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

BEGIN=1546300800 # 2019-01-01 00:00 UTC
AUDIT_END=1609459200 # no outcomes used, end clock audit in 2020
MINUTE=60
HOUR=3600
REPORT=15*MINUTE
LAG=REPORT+MINUTE
DELAYED=HOUR+MINUTE
EXTREME=24*HOUR
OFFSETS=(-3600,-300,-60,0,60,300,3600)
HOME=STORE/'minute'
LOG=AREA/'minute'
SIGNED=LOG/'clock.json'
PRICE=('open','high','low','close','volume')
FIELDS=('ts','symbol',*PRICE)
PRIMARY='SPY'


def restrictions(end,key):
    f=file(key);quoted=verify(key)
    assert read(asset(key))['catalogue']==quoted
    assert end<=int(timeline().max())
    bounds=[('ts','>=',datetime.fromtimestamp(BEGIN,timezone.utc)),
            ('ts','<',datetime.fromtimestamp(int(end)-LAG,timezone.utc))]
    stamp=pq.ParquetFile(f).schema_arrow.field('ts').type
    assert pa.types.is_timestamp(stamp) and stamp.tz=='UTC'
    return f,bounds


def fetch(end,key):
    f,bounds=restrictions(end,key)
    d=pq.read_table(f,columns=list(FIELDS),filters=bounds,use_threads=False,pre_buffer=False)
    stamp=d['ts'].cast(pa.timestamp('s',tz='UTC')).cast(pa.int64()).to_numpy()
    assert np.all(stamp%MINUTE==0)and np.all(stamp>=BEGIN)and np.all(stamp+LAG<end)
    assert set(d['symbol'].unique().to_pylist())<={key}
    a=np.column_stack([d[k].to_numpy()for k in PRICE]).astype(float)
    c=stamp.argsort(kind='stable');t=stamp[c];x=a[c]
    unique=~pd.Index(t).duplicated(keep=False)
    syntax=np.isfinite(x).all(1)&(x>0.).all(1)
    good=(x[:,2]<=x[:,:4].min(1))&(x[:,1]>=x[:,:4].max(1))
    take=unique&syntax&good
    assert np.all(np.diff(t[take])>0)
    return dict(start=t[take],released=t[take]+LAG,price=x[take]),dict(input=len(stamp),
             duplicate=int((~unique).sum()),nonpositive=int((~syntax).sum()),
             inconsistent=int((~good).sum()),retained=int(take.sum()))


def registry(key):return LOG/(key+'.json')
def physical(key):return HOME/(key+'.npz')


def params(key):
    return dict(signal=sha(asset(key)),code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
                source=sha(Path(value_crossmarket.__file__)),minutes=MINUTE,report=REPORT,
                begin=BEGIN,end=int(timeline().max()),columns=list(FIELDS),pyarrow=pa.__version__)


def build(key):
    start=monotonic();out=registry(key);p=physical(key);cfg=params(key)
    if out.exists():assert read(out)['spec']==cfg and read(out)['file']==sha(p);return
    x,meta=fetch(cfg['end'],key)
    if not p.exists():save_npz(p,**x)
    else:
        with np.load(p,allow_pickle=False)as g:
            for k,v in x.items():np.testing.assert_array_equal(g[k],v)
    publish(out,dict(spec=cfg,file=sha(p),counts=meta,seconds=monotonic()-start,utc=utc()))
    print(utc(),key,meta,round(monotonic()-start,2),flush=True)


@lru_cache(4)
def minutes(key):
    f=registry(key);p=physical(key);meta=read(f)
    assert meta['spec']==params(key)and meta['file']==sha(p)
    with np.load(p,allow_pickle=False)as d:return dict(d)


def gaps(t,snapshot,end):
    j=np.searchsorted(t,end,side='right')-1
    flag=(j>=0)&(end-t[j]<=15)
    return np.where(flag,snapshot[j],np.nan)


def prices(d,target):
    t=d['start']+MINUTE
    ids=np.searchsorted(t,target)
    i=ids.clip(max=len(t)-1)
    return np.where(t[i]==target,d['price'][i,3],np.nan)


def check(key):
    d=minutes(key);q=ticks();t=q['stamp'];v=q['matrix'][:,QUOTES.index(key)]
    t0=d['start']+MINUTE
    stamp=t0[t0<AUDIT_END]
    g=pd.to_datetime(stamp,unit='s',utc=True).tz_convert(LOCAL_ZONE)
    hh=g.hour*60+g.minute
    ok=(hh>=610)&(hh<=888)&(g.weekday<5)
    isdst=(stamp//60-hh)%1440==240
    rows=[]
    for dst in (False,True):
        u=stamp[ok&(isdst==dst)]
        y=np.log(prices(d,u)/prices(d,u-5*MINUTE))
        for k in OFFSETS:
            w=u+k
            other=np.log(gaps(t,v,w)/gaps(t,v,w-5*MINUTE))
            take=np.isfinite(y)&np.isfinite(other)
            if take.sum()<30:continue
            rows.append(dict(symbol=key,dst=dst,lag=k,n=int(take.sum()),
                 rho=float(np.corrcoef(y[take],other[take])[0,1]),
                 mad_bp=float(1.e4*np.abs(y[take]-other[take]).mean())))
    return rows


def aligned(rows):
    assert len(rows)>0
    for dst in (False,True):
        x=[d for d in rows if d['symbol']==PRIMARY and d['dst']==dst]
        assert len(x)==len(OFFSETS)
        if max(x,key=lambda r:r['rho'])['lag']!=0:return False
    return True


def assemble():
    tick=monotonic()
    cfg=dict(code=sha(Path(__file__)),offsets=list(OFFSETS),cutoff=AUDIT_END,all=list(FUNDS),
        training=sha(SETUP),sources=[sha(registry(k))for k in FUNDS],reference=sha(BASEBOOK/'complete.json'),
        parent=sha(Path(value_snaptime.__file__)),seed=SEED,seeds=list(SEEDS))
    if SIGNED.exists():assert read(SIGNED)['spec']==cfg;return
    rows=[r for key in FUNDS if key in QUOTES for r in check(key)]
    for k in FUNDS:
        for dst in (False,True):
            a=[r for r in rows if r['symbol']==k and r['dst']==dst]
            if a:print(k,dst,[(r['lag'],round(r['rho'],3))for r in a])
    publish(SIGNED,dict(spec=cfg,table=table(SIGNED.with_suffix('.csv'),rows),
        recognized=aligned(rows),utc=utc(),seconds=monotonic()-tick))


def permit():
    assert read(SIGNED)['recognized']and read(SIGNED)['table']==sha(SIGNED.with_suffix('.csv'))
    return sha(SIGNED)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('products',nargs='+',choices=('pilot','peer','check','all'))
    a=p.parse_args()
    for g in a.products:
        if g=='check':assemble();continue
        for key in (FUNDS if g=='all'else GROUPS[g]):build(key)
        if g=='all':assemble()
