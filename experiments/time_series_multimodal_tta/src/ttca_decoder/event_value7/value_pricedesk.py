"""One typed, time-addressed evidence store for all questions. No target-based routes or outcomes."""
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
from value_fundindex import (VERSION,FORM,DUE,OFFSET,ASSETS,LABELS,archive as funds,
         SIZES,metric as fund,values as describe,WINDOW,STEP,GAP)
import value_fundindex
from value_pairprints import (FEATURES as CHAIN_FIELDS,SIGN as OPTIONS,tape)
from value_fundindex import METRICS
from value_cardsheet import (load as sheets,MARK as BULLETINS,WORDS)
from value_data import prefix,input_path,limits
from value_assimilate import state,posterior
from value_entrant import informative,STAMP
import value_cardsheet,value_pairprints,warnings

AREA_=OUT/'witness'
SHELF=AREA_/'fields'
SIGNED=SHELF/'complete.json'
PREVIOUS='existing'
CASH='fund'
OPTION='chain'
ADDED=(CASH,OPTION)
MEASURES=dict(zip(METRICS,('log return percent from opening print to last trade','intraday high to low range percent',
   'log dollar turnover','realized volatility over adjacent minutes percent',
   'last trade vs volume weighted minute closes percent','closing location in price range')))
CHAIN=dict(zip(CHAIN_FIELDS,('near-money paired call and put traded prices percent of SPY',
   'same-strike paired premium normalized by square root of calendar days to expiry',
   'out of money put to call traded premium log ratio','put fraction of trades by volume',
   'log near-money contract volume','expiry days of the nearest traded pair')))
DELIVERY='single indexed measurement, finite value required to update'
BASE=('mean','maximum','minimum','change','last')
CYCLE='session ending 20 minutes before decision'
OPT='SPY near-dated ETF options with one to eight calendar days to expiry'
REPORTS=tuple(('00','session')if x==0 else (str(x),str(x)+' minutes') for x in SIZES)
EARLY='early'
TRAIN='fit'
CLOSE='cal'
PHASES=(CLOSE,'review')
ALL=(EARLY,TRAIN,*PHASES)


def summarize(x,op):
    assert x.ndim==2 and op in BASE
    ok=np.isfinite(x);i=np.arange(len(x));m=ok.sum(1)
    first=ok.argmax(1);last=x.shape[1]-ok[:,::-1].argmax(1)-1
    if op=='last':v=x[i,last]
    elif op=='change':v=np.where(m>1,x[i,last]-x[i,first],np.nan)
    elif op=='mean':v=np.where(ok,x,0.).sum(1)/np.maximum(1,m)
    elif op=='minimum':v=np.min(np.where(ok,x,np.inf),axis=1)
    else:v=np.max(np.where(ok,x,-np.inf),axis=1)
    return np.where(m>0,v,np.nan)


def mapping(index,times):
    i=np.searchsorted(index,times);i=i.clip(max=len(index)-1)
    return i,index[i]==times


def old(t):
    for j,d in enumerate(sheets(t)):
        typ,source,title=d['key']
        for col,name in enumerate(d['fields']):
            text=WORDS[typ][name]
            x=d['x'][:,:,col]
            if name=='age':continue
            for how in (BASE if d['width']>1 else ('last',)):
                v=summarize(x,how)
                pay=np.where(d['time']>0,d['weight'],0)
                assert np.all(pay[np.isfinite(v)]>0)
                label=dict(family=PREVIOUS,source=source,title=title,
                   service=typ,field=name,quantity=text,summary=how,feature=col,window=d['width'],
                   axis=d['axis'],timing=d['description'],product=j)
                yield label,v,d['time'],pay,np.isfinite(x).sum(1)


def attach(u,raw):
    at,used=mapping(raw['time'],u['times'])
    v=np.where(used,raw['value'][at],np.nan)
    clock=np.where(used,raw['at'][at],0)
    n=np.where(used,raw['count'][at],0)
    return v,clock,(n>0).astype(int),n


def listed(u,extra):
    for key,title in FUNDS.items():
        for metric in METRICS:
            for size in SIZES:
                raw=fund(key,metric,size,extra)
                label=dict(family=CASH,source=key,title=title,
                   service='intraday',field=metric,quantity=MEASURES[metric],summary='observed',
                   feature=METRICS.index(metric),window=size,axis='retrospective',timing=CYCLE,product=ASSETS.index(key))
                yield (label,*attach(u,raw))


def derivative(feature,op,size,extra):
    z=tape();f=funds()
    width=WINDOW-extra
    sl=slice(width-(size or width),width)
    x=z['matrix'][:,sl,feature];ok=f['ok'][:,sl].copy()
    if size:ok&=ok.sum(1)[:,None]==size
    v=np.where(ok,x,np.nan);at=f['stamp'][:,sl]+LAG
    available=np.isfinite(v);n=available.sum(1)
    latest=np.where(available,at,0).max(1)
    r=summarize(v,op)
    coverage=((2*n>=ok.sum(1))&available[:,-GAP:].any(1))if size else available[:,-GAP:].any(1)
    assert np.all(latest<z['times']-extra*MINUTE)
    return dict(time=z['times'],value=np.where(coverage,r,np.nan),at=latest,count=n)


def derivatives(u,extra):
    for j,name in enumerate(CHAIN_FIELDS):
        if name=='tenor':continue
        for how in ('mean','change','last'):
            for size in SIZES:
                a=derivative(j,how,size,extra)
                label=dict(family=OPTION,source='SPY options',title=OPT,
                   service='derivative',field=name,quantity=CHAIN[name],summary=how,feature=j,window=size,
                   axis='retrospective',timing=CYCLE,product=0)
                yield (label,*attach(u,a))


def check(x,clock,bill,count,cut):
    assert not (np.isinf(x).any()or (bill<0).any()or(count<0).any())
    assert np.all((clock==0)|((clock>0)&(clock<cut[:,None])))
    np.testing.assert_array_equal(clock>0,bill>0)
    assert np.all(((count>0)&(bill>0))|~np.isfinite(x))


def encode(rows):
    meta=[d[0]for d in rows]
    return meta,{k:np.column_stack([d[i]for d in rows])for i,k in enumerate(('x','at','bill','n'),1)}


def create(t):
    u=data(t);rows=list(old(t));n=len(rows)
    _,visible=mapping(funds()['times'],u['times'])
    values=dict(times=u['times'],ids=u['ids'])
    if visible.any():
        new=list(listed(u,0))+list(derivatives(u,0));rows+=new
        slow=list(listed(u,60))+list(derivatives(u,60))
        labels,arrays=encode(slow)
        assert labels==[d[0]for d in new]
        check(*arrays.values(),u['times'])
        values.update({'late_'+k:v for k,v in arrays.items()})
    assert rows
    names,d=encode(rows);check(*d.values(),u['times']);values.update(d)
    return names,n,values


def params():
    return dict(software=sha(Path(__file__)),time=sha(SETUP),prices=sha(VERSION),options=sha(OPTIONS),
       reports=sha(BULLETINS),seed=SEED,seeds=list(SEEDS),contract=DELIVERY,periods=list(SIZES),
       external=[sha(Path(m.__file__))for m in (value_fundindex,value_pairprints,value_cardsheet)])


def build():
    tic=monotonic();cfg=params()
    if SIGNED.exists():assert read(SIGNED)['spec']==cfg;return
    files={}
    for t in TASKS:
        f=SHELF/(t+'.json');p=f.with_suffix('.npz')
        if not f.exists():
            records,b,data_=create(t)
            if p.exists():
                with np.load(p,allow_pickle=False)as a:
                    for k,v in data_.items():np.testing.assert_array_equal(a[k],v)
            else:save_npz(p,**data_)
            publish(f,dict(spec=cfg,records=records,first=b,digest=sha(p)))
        m=read(f);assert m['spec']==cfg and m['digest']==sha(p)
        files[t]=sha(f)
        print(utc(),t,m['first'],len(m['records']),round(monotonic()-tic,2),flush=True)
    publish(SIGNED,dict(spec=cfg,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(7)
def catalogue(t):
    a=read(SIGNED);f=SHELF/(t+'.json');p=f.with_suffix('.npz');m=read(f)
    assert a['spec']==params()and a['files'][t]==sha(f)and m['digest']==sha(p)
    with np.load(p,allow_pickle=False)as g:d=dict(g)
    return m['records'],m['first'],d


def get(t,s,extra=False):
    z=state(t,s);meta,n,d=catalogue(t)
    np.testing.assert_array_equal(d['ids'][z['ix']],z['ids'])
    a={}
    for key in ('x','at','bill','n'):
        v=d[key][z['ix']]
        if extra and n<v.shape[1]:v[:,n:]=d['late_'+key][z['ix']]
        a[key]=v
    check(*a.values(),z['times'])
    return meta,a


if __name__=='__main__':ArgumentParser().parse_args();build()
