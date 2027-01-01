"""Archive genuinely traded short-dated option bars. The expiry date is not the observation date."""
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
from value_marketclock import (BEGIN,AUDIT_END,MINUTE,HOUR,REPORT,LAG,DELAYED,OFFSETS,SIGNED,
                  minutes,prices,restrictions,permit,PRIMARY as ANCHOR)
from value_data import training,stats,vote
import pyarrow.dataset as ds
import value_marketclock

ROOT=AREA/'contracts'
FOLDER=STORE/'contracts'
SPAN=8
SHARD=131072
VARS=('ts','expiry','right','strike','close','volume')
HORIZON=20 # final local lookback offset, in minutes
LABEL='SPY'
START=MINUTE # exclude the first minute when making a pre-open query


def market_clocks():
    c=timeline();c=c[c>=BEGIN];a=np.asarray([us_open(t//DAY)for t in c])
    # Only timestamps that fall inside the session of this publication service.
    return c[(c>a)&(c<=a+390*MINUTE)]


def near_date(t,expiry,starts,ends):
    assert np.all(np.diff(starts)>0)and np.all(np.diff(ends)>0)
    day=t//DAY
    life=expiry-day
    j=starts.searchsorted(t,side='right')-1
    return (j>=0)&(t<ends[j])&(life>=1)&(life<=SPAN)


def batches(key,times):
    end=int(times.max())
    f,bounds=restrictions(end,key)
    assert key.startswith(LABEL)
    quote=ds.dataset(str(f),format='parquet')
    a,b=[v[-1]for v in bounds]
    filt=((ds.field('ts')>=pa.scalar(a,type=quote.schema.field('ts').type))&
          (ds.field('ts')<pa.scalar(b,type=quote.schema.field('ts').type))&
          (ds.field('underlying')==LABEL))
    session=np.array([us_open(t//DAY)for t in times])
    last=times-HORIZON*MINUTE
    assert np.all(last<times-LAG)
    for frame in quote.to_batches(columns=list(VARS),filter=filt,batch_size=SHARD,
                     use_threads=False,batch_readahead=0,fragment_readahead=0):
        t=frame['ts'].cast(pa.timestamp('s',tz='UTC')).cast(pa.int64()).to_numpy()
        expiry=frame['expiry'].cast(pa.int32()).to_numpy()
        assert np.all(t%MINUTE==0)and np.all(t+LAG<end)
        ok=near_date(t,expiry,session,last)
        if not ok.any():
            yield len(t),None
            continue
        x=frame.filter(pa.array(ok))
        typ=x['right'].to_numpy(zero_copy_only=False)
        assert set(typ)<={'C','P'}
        yield len(t),dict(stamp=t[ok],expiry=expiry[ok],call=typ=='C',
            strike=x['strike'].to_numpy(),price=x['close'].to_numpy(),volume=x['volume'].to_numpy())


def path(key):return FOLDER/(key+'.npz')
def meta(key):return ROOT/(key+'.json')


def params(key):
    return dict(software=sha(Path(__file__)),catalogue=sha(asset(key)),time=permit(),
           names=list(VARS),chunk=SHARD,cut=HORIZON,span=SPAN,seed=SEED,seeds=list(SEEDS),
           raw=sha(Path(value_marketclock.__file__)),release=LAG,pyarrow=pa.__version__)


def prepare(key):
    cfg=params(key);start=monotonic();m=meta(key);p=path(key)
    if m.exists():assert read(m)['spec']==cfg and read(m)['hash']==sha(p);return
    times=market_clocks();log=Counter();data=defaultdict(list)
    for n,x in batches(key,times):
        log['bars']+=n
        if x is None:continue
        log['session']+=len(x['stamp'])
        price=x['price'];volume=x['volume'];strike=x['strike']
        flag=(price>0)&(strike>0)&(volume>0)&np.isfinite(price+volume+strike)
        log['invalid']+=int((~flag).sum())
        for j,v in x.items():data[j].append(v[flag])
    a={j:np.concatenate(v)for j,v in data.items()}
    i=np.lexsort((a['call'],a['strike'],a['expiry'],a['stamp']))
    # Exclude all repeats of a time x contract rather than choose a later correction.
    repeat=np.ones(len(i)-1,bool)
    for j in ('stamp','expiry','strike','call'):repeat&=a[j][i[:-1]]==a[j][i[1:]]
    conflict=np.r_[False,repeat]|np.r_[repeat,False]
    i=i[~conflict]
    log['duplicates']=int(conflict.sum());log['used']=len(i)
    dataset={j:v[i]for j,v in a.items()}
    assert np.all(dataset['stamp']+LAG<times.max())
    if p.exists():
        with np.load(p,allow_pickle=False)as r:
            for j,v in dataset.items():np.testing.assert_array_equal(r[j],v)
    else:save_npz(p,**dataset)
    publish(m,dict(spec=cfg,hash=sha(p),events=len(times),counts=dict(log),
        seconds=monotonic()-start,utc=utc()))
    print(utc(),key,dict(log),round(monotonic()-start,2),flush=True)


def records(key):
    f=meta(key);p=path(key)
    assert read(f)['spec']==params(key)and read(f)['hash']==sha(p)
    with np.load(p,allow_pickle=False)as r:return dict(r)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('years',type=int,nargs='+',choices=YEARS)
    for y in p.parse_args().years:prepare(LABEL+str(y))
