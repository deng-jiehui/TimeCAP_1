"""New York sessions of point-in-time, same-day fund and note activity for an open query."""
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
from value_dailychain import (ROOT as CHAINS,records as read_chain,meta as contract,
        market_clocks,HORIZON,SPAN)
import value_dailychain

WINDOW=390
OFFSET=(0,60) # nominal end lag in addition to HORIZON
DIR=AREA/'aggregate'
PRIVATE=STORE/'aggregate'
LABELS=('open','high','low','close','volume')
ASSETS=list(FUNDS)
STEP=MINUTE
GAP=5
DUE=HORIZON*MINUTE
VERSION=DIR/'timed.json'
FORM=PRIVATE/'timed.npz'
NOTE_START=int(datetime(2019,5,2,tzinfo=timezone.utc).timestamp())
METRICS=('return','range','turnover','volatility','finish','location')
SIZES=(0,60,30)
ORDINARY=(0,60)


def axis(events):
    # The last bar starts one minute before the end of this chosen observation window.
    origin=np.array([us_open(x//DAY)for x in events])
    assert np.all((events-origin)%MINUTE==0)
    end=events-DUE
    assert np.all(origin<end)and np.all(origin+WINDOW*MINUTE>=end)
    stamps=end[:,None]+np.arange(-WINDOW,0,dtype='i8')[None]*MINUTE
    good=(stamps>=origin[:,None])
    assert np.all(stamps+LAG<events[:,None])
    return stamps,good


def fill(d,stamp,eligible,key):
    t=d['start'];assert np.all(np.diff(t)>0)
    i=t.searchsorted(stamp).clip(max=len(t)-1)
    use=eligible&(t[i]==stamp)
    if key=='VXX':use&=(stamp>=NOTE_START)
    v=np.where(use[...,None],d['price'][i],np.nan)
    return v


def config():
    return dict(code=sha(Path(__file__)),inputs=permit(),parents=[sha(Path(x.__file__))for x in
        (value_dailychain,value_marketclock)],seed=SEED,seeds=list(SEEDS),cut=HORIZON,
        delay=LAG,fields=list(LABELS),assets=list(ASSETS),base=sha(SETUP),version=MARKET_VERSION)


def build():
    tic=monotonic();cfg=config()
    if VERSION.exists():assert read(VERSION)['spec']==cfg and read(VERSION)['file']==sha(FORM);return
    events=market_clocks()
    stamp,good=axis(events)
    matrix=[];summary=[]
    for key in ASSETS:
        values=fill(minutes(key),stamp,good,key)
        active=np.isfinite(values[:,:,0])
        assert not (active&~good).any()
        matrix.append(values)
        summary.append(dict(asset=key,events=len(events),minutes=int(active.sum()),any=int(active.any(1).sum()),
           last=int(active[:,-1].sum()),recent=int(active[:,-GAP:].any(1).sum()),
           full=int((active==good).all(1).sum())))
        print(utc(),key,summary[-1]['recent'],round(monotonic()-tic,2),flush=True)
    out=dict(times=events,stamp=stamp,ok=good,x=np.stack(matrix,axis=0))
    if not FORM.exists():save_npz(FORM,**out)
    else:
        with np.load(FORM,allow_pickle=False)as g:
            for k,v in out.items():np.testing.assert_array_equal(g[k],v)
    publish(VERSION,dict(spec=cfg,file=sha(FORM),rows=table(VERSION.with_suffix('.csv'),summary),
        seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def archive():
    m=read(VERSION)
    assert m['spec']==config()and m['file']==sha(FORM)
    with np.load(FORM,allow_pickle=False)as q:return dict(q)


def values(bars,mask,which):
    # One sequence per event. No imputation. Gaps are charged and may prevent an answer.
    assert mask.shape==bars.shape[:2]
    assert which in METRICS
    n=len(mask);i=np.arange(n)
    o,h,l,c,qty=bars.transpose(2,0,1)
    use=mask&np.isfinite(c)
    count=use.sum(1);width=mask.sum(1)
    start=use.argmax(1);end=use.shape[1]-1-use[:,::-1].argmax(1)
    a=o[i,start];b=c[i,end]
    valid=(count>=2)&((start-mask.argmax(1))<GAP)&(end>=use.shape[1]-GAP)
    valid&=count*2>=width
    if which=='return':v=100.*np.log(b/a)
    elif which=='turnover':v=np.log1p(np.where(use,c*qty,0.).sum(1))
    elif which=='volatility':
        # Realized variability over observed adjacent transactions only.
        adjacent=use[:,1:]&use[:,:-1]
        raw=np.diff(np.log(c),axis=1)
        v=100.*np.sqrt(np.where(adjacent,raw**2,0.).sum(1))
        valid&=adjacent.sum(1)*2>=np.maximum(width-1,1)
    elif which=='finish':
        size=np.where(use,qty,0.).sum(1)
        vw=np.where(use,c*qty,0.).sum(1)/np.maximum(1.e-12,size)
        with np.errstate(divide='ignore'):v=100.*np.log(b/vw)
    else:
        minimum=np.where(use,l,np.inf).min(1);maximum=np.where(use,h,-np.inf).max(1)
        with np.errstate(invalid='ignore',divide='ignore'):
            if which=='range':v=100.*np.log(maximum/minimum)
            else:v=(b-minimum)/(maximum-minimum)
    return np.where(valid&np.isfinite(v),v,np.nan),count,start,end


@lru_cache(2048)
def metric(key,which,duration=0,extra=0):
    assert extra in OFFSET and (duration==0 or 2<=duration<=WINDOW)
    d=archive();k=ASSETS.index(key)
    length=WINDOW-extra
    idx=slice(max(0,length-(duration or length)),length)
    mask=d['ok'][:,idx].copy()
    if duration:mask&=(mask.sum(1)==duration)[:,None]
    x=d['x'][k,:,idx]
    v,n,start,end=values(x,mask,which)
    stamp=d['stamp'][:,idx];rows=np.arange(len(v))
    at=stamp[rows,end]+LAG
    assert (at<d['times']-extra*MINUTE).all()
    return dict(time=d['times'],value=v,started=np.where(n>0,stamp[rows,start],0),
           at=np.where(n>0,at,0),count=n)


if __name__=='__main__':ArgumentParser().parse_args();build()
