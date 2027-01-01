"""Construct time-local measures of traded option activity. No closing settlement or future expiry outcome."""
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

HOME=AREA/'observations'
DATA=STORE/'observations'
FEATURES=('pair','premium','skew','share','activity','tenor')
SIGN=HOME/'observations.json'
BLOB=DATA/'paid.npz'
NEAR=.005
MARGIN=.05
PAIR_CAP=.2
CHUNK=16
SMALL=1.e-6


def interactions(stamp,expiry,call,strike,price,volume):
    # A pair requires a put and a call at the exact same minute, expiry and strike.
    i=np.flatnonzero((stamp[1:]==stamp[:-1])&(expiry[1:]==expiry[:-1])&
                (strike[1:]==strike[:-1])&call[1:]&~call[:-1])
    return i


def aligned(issued,spot,minute,bars,allowed):
    n=len(spot);r=np.full((n,len(FEATURES)),np.nan)
    count=np.zeros(n,int);pairs=count.copy()
    ts=bars['stamp']
    if not len(ts):return r,count,pairs
    index=minute.searchsorted(ts)
    assert (index<n).all() and np.array_equal(ts,minute[index]) and allowed[index].all()
    assert (ts+LAG<issued).all()
    underlying=spot[index]
    raw=bars['strike'];price=bars['price'];vol=bars['volume']
    side=bars['call'];dates=bars['expiry'];tenor=dates-ts//DAY
    assert (tenor>0).all() and (tenor<=SPAN).all()
    # Use only the same minute's publicly traded underlying, never a later close.
    gap=raw/underlying-1.
    eligible=(np.abs(gap)<=MARGIN)&(price/underlying<PAIR_CAP)
    j=index[eligible]
    count=np.bincount(j,minlength=n)
    def total(x):
        return np.bincount(j,weights=x[eligible],minlength=n)
    out=gap*np.where(side,1.,-1.)>=0.
    calls=total(vol*side);puts=total(vol*(~side))
    flow=total(vol*price*side*out);down=total(vol*price*(~side)*out)
    valid=(calls>0)&(puts>0)
    # Volume does not identify buyer, seller, or opening versus closing trades.
    r[valid,2]=np.log((down[valid]+1.)/(flow[valid]+1.))
    r[valid,3]=puts[valid]/(puts[valid]+calls[valid])
    r[valid,4]=np.log1p(calls[valid]+puts[valid])
    match=interactions(**bars)
    match=match[eligible[match]&eligible[match+1]&(np.abs(gap[match])<=NEAR)]
    if len(match):
        tie=np.lexsort((raw[match],np.abs(gap[match]),dates[match],index[match]))
        selected=match[tie];cursor=index[selected]
        ids=selected[np.r_[True,np.diff(cursor)!=0]]
        pos=index[ids]
        pair=(price[ids]+price[ids+1])/underlying[ids]*100.
        # Raw combined premium and the same quantity per square root calendar day.
        # Neither is an implied probability nor an executable bid/offer.
        r[pos,0]=pair
        r[pos,1]=pair/np.sqrt(tenor[ids])
        r[pos,5]=tenor[ids]
        pairs=np.bincount(index[match],minlength=n)
    return r,count,pairs


def settings():
    return dict(code=sha(Path(__file__)),funds=sha(VERSION),raw=[sha(contract(k))for k in DERIVATIVES],
        candidates=list(DERIVATIVES),source=sha(Path(value_dailychain.__file__)),
        options=list(FEATURES),width=MARGIN,ratio=PAIR_CAP,relative_strike=NEAR,
        release=LAG,days=SPAN,seed=SEED,seeds=list(SEEDS))


def parts(events):
    # The same trading day can contain expiries in two adjacent years.
    for code in DERIVATIVES:
        stop=int(code[-4:]);g=read_chain(code)
        assert np.all((g['expiry'].astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970)==stop)
        first=0
        for i,t in enumerate(events):
            last=g['stamp'].searchsorted(t)
            if last>first:
                yield i,code,{k:v[first:last]for k,v in g.items()}
            first=last
        assert first==len(g['stamp'])


def build():
    tic=monotonic();cfg=settings()
    if SIGN.exists():assert read(SIGN)['spec']==cfg and read(SIGN)['blob']==sha(BLOB);return
    f=funds();events=f['times'];x=f['x'][ASSETS.index(ANCHOR),:,:,3]
    a=np.full((*x.shape,len(FEATURES)),np.nan)
    n=np.zeros(x.shape,int);pairs=n.copy();bill=n.copy()
    flags=[]
    for i,key,g in parts(events):
        value,hits,matched=aligned(events[i],x[i],f['stamp'][i],g,f['ok'][i])
        # Disjoint expiry volumes add. Do not combine the two ratios by silently
        # averaging at the year boundary. Rebuild the day with both expiry sets below.
        if bill[i].sum():flags.append(i)
        else:
            a[i]=value;n[i]=hits;pairs[i]=matched
        bill[i]+=np.bincount(f['stamp'][i].searchsorted(g['stamp']),minlength=WINDOW)
    if flags:
        extra=defaultdict(list)
        for i,key,g in parts(events):
            if i in flags:extra[i].append({k:v.copy()for k,v in g.items()})
        for i in flags:
            pieces=extra[i]
            both={k:np.concatenate([u[k]for u in pieces])for k in pieces[0]}
            order=np.lexsort((both['call'],both['strike'],both['expiry'],both['stamp']))
            g={k:v[order]for k,v in both.items()}
            a[i],n[i],pairs[i]=aligned(events[i],x[i],f['stamp'][i],g,f['ok'][i])
    assert np.all(pairs*2<=n)and np.all(n<=bill)and not np.any(np.isinf(a))
    details=dict(matrix=a,times=events,raw=bill,eligible=n,paired=pairs)
    if not BLOB.exists():save_npz(BLOB,**details)
    else:
        with np.load(BLOB,allow_pickle=False)as old:
            for k,v in details.items():np.testing.assert_array_equal(old[k],v)
    rows=[]
    for j,name in enumerate(FEATURES):
        ok=np.isfinite(a[:,:,j]);rows.append(dict(metric=name,minutes=int(ok.sum()),
              offered=int(ok.any(1).sum()),recent=int(ok[:,-GAP:].any(1).sum())))
    publish(SIGN,dict(spec=cfg,blob=sha(BLOB),summary=table(SIGN.with_suffix('.csv'),rows),
       years=list(YEARS),coincident=len(flags),bars=int(bill.sum()),eligible=int(n.sum()),pairs=int(pairs.sum()),
       seconds=monotonic()-tic,utc=utc()))
    print(utc(),len(events),bill.sum(),n.sum(),pairs.sum(),len(flags),round(monotonic()-tic,2),flush=True)


@lru_cache(1)
def tape():
    g=read(SIGN)
    assert g['spec']==settings()and g['blob']==sha(BLOB)
    with np.load(BLOB,allow_pickle=False)as d:return dict(d)


if __name__=='__main__':ArgumentParser().parse_args();build()
