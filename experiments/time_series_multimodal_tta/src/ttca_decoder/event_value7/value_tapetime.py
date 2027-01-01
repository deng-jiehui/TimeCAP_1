"""Clock verification for externally archived SPY bars. No direct exchange feed equivalence is assumed."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_data import CACHE
from value_sources import SESSION,save,hashkey
from urllib.parse import urlsplit
from zipfile import ZipFile
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB
from datetime import datetime,timezone
import csv,json,re,os,time,io
from value_public_tape import AREA,LOCAL,HOME,PART,SOURCES,archive,signature,stream
from value_tickbook import timeline,aligned,load as tape,OFFSET,RESOLUTION,LAG,MINUTE,PAUSE,file as tape_file
from value_teacherlog import feed as quotes
from zoneinfo import ZoneInfo
import value_public_tape,value_tickbook,sqlite3
from datetime import timedelta

CODE='transactions'
DAYS=20
MINIMUM=12
H=3600
LENGTH=300
LAGGED=600
RESERVE=H  # ambiguity between NY wall clock and a fixed offset; never advance availability
LOCAL_ZONE=ZoneInfo('America/New_York')
REFERENCE='SPXUSD'
FIRST_YEAR=2019
OFFSETS=(-3600,-1800,-300,0,300,1800,3600)
DATE_PATTERN='%Y-%m-%d %H:%M:%S.%f'
TAG=AREA/'bars.json'
CLOCK=LOCAL/'timed_bars.npz'
EXPECTED='Date|Time|Open|High|Low|Last|Volume|# of Trades|OHLC Avg|HLC Avg|HL Avg|Bid Volume|Ask Volume|Volume|VWAP'


def clock(ts):
    return datetime.fromtimestamp(int(ts),timezone.utc).astimezone(LOCAL_ZONE)


def minute(t):
    d=clock(t)
    return d.hour*60+d.minute


def parse(source,bound):
    t=[];bars=[];log=Counter()
    rows=csv.reader(source,skipinitialspace=True)
    assert '|'.join(next(rows))==EXPECTED
    for row in rows:
        when=int(datetime.strptime(row[0]+' '+row[1],DATE_PATTERN).replace(tzinfo=timezone.utc).timestamp())
        if when+LENGTH+LAGGED+RESERVE>=bound:continue
        entry=np.array(row[2:],float)
        a,h,l,c,v,n=entry[:6]
        assert len(entry)==13 and l<=a<=h and l<=c<=h and min(l,v)>0. and np.isfinite(entry).all()
        if n<=0.:
            log['missing trade count, discarded']+=1
            continue
        assert when%LENGTH==0 and v==entry[-2]
        if entry[9]+entry[10]!=v:log['imbalance unverified']+=1
        # Discard bid/ask estimates and precomputed VWAP, which lack an independent aggregation specification.
        t.append(when);bars.append(entry[:6])
    t=np.asarray(t,int)
    assert np.all(np.diff(t)>0)
    return t,np.stack(bars),log


def coherence(t,p,d,lags=OFFSETS):
    # Validate the start of the historical bars against an unrelated as-of quote archive, not the outcomes.
    # Restrict clock checks to 2019. A bar stamped at its opening becomes public after it ends and an extra pause.
    age=np.asarray([int(clock(z).dst().total_seconds()>0)for z in t])
    candidates={}
    for dst in (0,1):
        previous=np.r_[False,np.diff(t)==LENGTH]
        keep=previous&(age==dst)
        x=np.diff(np.log(p),prepend=0.)[keep]
        scores={}
        for lag in lags:
            target=t[keep]+LENGTH+PAUSE+lag
            old=d.reindex(target-LENGTH).to_numpy()
            new=d.reindex(target).to_numpy()
            y=np.log(new/old)
            yes=np.isfinite(y)
            scores[str(lag)]=dict(n=int(yes.sum()),rho=float(np.corrcoef(y[yes],x[yes])[0,1]))
        candidates[str(dst)]=scores
    return candidates


def params():
    return dict(code=sha(Path(__file__)),source=sha(archive(CODE).with_suffix('.json')),date=DATE_PATTERN,
        interval=LENGTH,zone=str(LOCAL_ZONE),buffer=LAGGED,reserve=RESERVE,reference=sha(tape_file(REFERENCE)),
        block=FIRST_YEAR,offsets=list(OFFSETS),seed=SEED,seeds=list(SEEDS),cut=sha(SETUP))


def check(d):
    # The independent quote archive declares fixed EST; bars have an empirical one-hour summer conflict.
    # Audit the conflict itself and delay ALL bars by the entire hour, even in winter.
    for dst,group in d.items():
        key=str(int(dst)*H)
        rho=group[key]['rho']
        assert group[key]['n']>1000 and rho>.6
        assert all(x['rho']<rho-.2 for k,x in group.items()if k!=key)


def run():
    if TAG.exists():load_();return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    bound=int(timeline().max())
    with stream(CODE)as f:t,values,count=parse(f,bound)
    eligible=t<int(datetime(FIRST_YEAR+1,1,1,tzinfo=timezone.utc).timestamp())
    import pandas as pd
    at,bid=quotes(REFERENCE)
    curve=coherence(t[eligible],values[eligible,3],pd.Series(bid,index=at))
    for name,g in curve.items():print(name,{k:round(r['rho'],4)for k,r in g.items()})
    check(curve)
    minute_=np.array([minute(k)for k in t])
    x=dict(time=t,price=values,local=minute_,released=t+LENGTH+LAGGED+RESERVE)
    if not CLOCK.exists():save_npz(CLOCK,**x)
    else:
        with np.load(CLOCK,allow_pickle=False)as r:
            for k,v in x.items():np.testing.assert_equal(r[k],v)
    publish(TAG,dict(cfg=params(),alignment=curve,checks=dict(count),n=len(t),hash=sha(CLOCK),
          seconds=monotonic()-start,utc=utc()))
    print(utc(),len(t),count)


@lru_cache(1)
def load_():
    d=read(TAG)
    assert d['cfg']==params()and sha(CLOCK)==d['hash']
    check(d['alignment'])
    with np.load(CLOCK,allow_pickle=False)as records_:return dict(records_)


if __name__=='__main__':ArgumentParser().parse_args();run()
