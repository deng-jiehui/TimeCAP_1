"""Register current and historical point-in-time facts, keeping proxy evidence separate from the target."""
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
from value_tapetime import (DAYS,MINIMUM,H,LENGTH,LAGGED,RESERVE,LOCAL_ZONE,REFERENCE,TAG,CLOCK,
    clock,minute,load_ as series)
from value_forumposts import (FINAL,DATABASE,SIGNED,QUALIFIED,DELAY,connection,reports as posts)
from value_partition import load as features,mark as aligned_stamp
import value_forumposts,value_tapetime

DEST=AREA/'price'
PHRASE='SPY exchange-traded fund'
CHANNEL='five-minute volumes'
MENU=(5,15,30,60,0)
DEFER=75*MINUTE
OPEN=570
CLOSE=960
EPSILON=1.e-12
SCALE=100.
QUALIFIER='Same archive as routine. No independent publication.'
TICKERS={'SPXUSD':'S&P 500','JPXJPY':'Nikkei 225','USDJPY':'US dollar yen'}


@lru_cache(1)
def dates():
    q=series()
    return np.unique(q['time']//DAY)


def date_(stamp):
    return datetime.fromtimestamp(int(stamp),timezone.utc).date()


def open_(day):
    d=date_(day*DAY)
    return int(datetime(d.year,d.month,d.day,9,30,tzinfo=LOCAL_ZONE).timestamp())


def period(cut,minutes,early):
    # One reporting endpoint for all calendar days. Never infer availability of late prints.
    day=int(cut)//DAY
    start=open_(day)
    if early:return start-H,start
    end=cut-DEFER
    if end>start+390*MINUTE or end<=start:return None
    lo=(end-minutes*MINUTE)if minutes else start
    if lo<start or (lo-start)%LENGTH or (end-start)%LENGTH:return None
    return lo,end


def timed_rows(d,low,high,cut):
    i=int(np.searchsorted(d['time'],low));j=int(np.searchsorted(d['time'],high))
    if i==j or (j-i)*LENGTH!=high-low:return None
    if d['time'][i]!=low or d['time'][j-1]+LENGTH!=high:return None
    if d['released'][j-1]>=cut:return None
    assert (np.diff(d['time'][i:j])==LENGTH).all()
    return slice(i,j)


def group_(cut,minutes,early=False):
    s=period(cut,minutes,early)
    if not s:return None
    lo,hi=s
    day=int(cut)//DAY
    d=series();hour=open_(day)
    current=timed_rows(d,lo,hi,cut)
    if current is None:return None
    ids=dates()
    idx=ids.searchsorted(day,'left')
    rows=[current];expected=[]
    # Up to 20 completed archive sessions, same relative time of day. No forward fill.
    for j in range(max(0,idx-DAYS),idx):
        origin=open_(int(ids[j]))
        old=timed_rows(d,origin+lo-hour,origin+hi-hour,cut)
        if old is not None:
            rows.append(old);expected.append(d['price'][old])
    return d['price'][current],expected,int(d['released'][current.stop-1]),rows


def fields(bars,past):
    a,h,l,c,v,n=bars.T
    total=v.sum();trades=n.sum()
    high=max(h);low=min(l);last=c[-1]
    step=np.log(np.r_[c[0]/a[0],c[1:]/c[:-1]])
    rate=SCALE*step.sum()
    out={'price change percent':rate,'absolute price change':abs(rate),
        'high minus low':SCALE*np.log(high/low),'high minus close':SCALE*np.log(high/last),
        'close minus low':SCALE*np.log(last/low),'realized variation':SCALE*np.linalg.norm(step),
        'volume':total,'trades':trades,'shares per trade':total/trades,
        'close in range':(last-low)/(high-low)if high>low else np.nan,
        'volume versus average':np.nan,'relative trade size':np.nan,'volume versus price change':np.nan,
        'relative variation':np.nan,'volume acceleration':np.nan,'volume weighted return':SCALE*(step@v)/total}
    if len(bars)>=2:out['volume acceleration']=np.log(v[-1]/np.mean(v[:-1]))
    if len(past)>=MINIMUM:
        volume=np.array([x[:,4].sum()for x in past])
        count=np.array([x[:,5].sum()for x in past])
        meanvol=np.mean(volume)
        rv=np.array([np.linalg.norm(np.diff(np.log(np.r_[x[0,0],x[:,3]])))for x in past])
        out['volume versus average']=np.log(total/meanvol)
        out['volume versus price change']=rate*np.log(total/meanvol)
        out['relative trade size']=np.log((total/trades)/np.mean(volume/count))
        out['relative variation']=np.log((np.linalg.norm(step)+EPSILON)/(rv.mean()+EPSILON))
    return out


def bars(cut,minutes,early=False):
    r=group_(cut,minutes,early)
    if r is None:return None
    current,previous,when,ids=r
    assert when<cut
    spans=[(int(i.start),int(i.stop))for i in ids]
    payload=fields(current,previous)
    return dict(issuer=PHRASE,axis='pre-market 60 minutes'if early else (
      str(minutes)+' minutes'if minutes else 'intraday'),cut=int(cut),at=when,views=spans,
      cost=sum(v-u for u,v in spans),average=len(previous),channel=CHANNEL,
      values=payload,receipt=digest([sha(TAG),spans]),proxy=True,repeated=False)


def reissued(ticker,cut,minutes):
    # Control only. These raw quote streams are already available to the routine predictor.
    px,ts=aligned(ticker,np.array([cut]))
    slots=minutes//5+1
    x=px[0,-slots:];arrival=ts[0,-slots:]
    if len(x)!=slots or not np.isfinite(x).all()or np.any(arrival<=0):return None
    if not np.all(np.diff(arrival)==RESOLUTION):return None
    assert arrival[-1]<cut
    gain=SCALE*np.log(x[-1]/x[0])
    cohort={'price change percent':gain,'high minus low':SCALE*np.log(x.max()/x.min()),
           'high minus close':SCALE*np.log(x.max()/x[-1]),'absolute price change':abs(gain)}
    return dict(issuer=ticker,axis=str(minutes)+' minutes',cut=int(cut),at=int(arrival[-1]),cost=slots,
        views=arrival.tolist(),average=0,channel=QUALIFIER,values=cohort,
        receipt=digest([ticker,arrival.tolist(),x.tolist()]),proxy=True,repeated=True)


def tools(cut):
    for minutes in MENU:
        yield PHRASE,str(minutes),bars(cut,minutes)
    yield PHRASE,'early',bars(cut,60,True)
    for symbol in TICKERS:
        for m in MENU:
            if m>0:yield symbol,str(m),reissued(symbol,cut,m)


def cfg():
    return dict(code=sha(Path(__file__)),transactions=sha(TAG),prior=[sha(tape_file(k))for k in TICKERS],
        seed=SEED,seeds=list(SEEDS),horizons=list(MENU),days=DAYS,buffer=LAGGED,reserve=RESERVE,
        defer=DEFER,minimum=MINIMUM,clock=sha(SETUP),files=[sha(Path(x.__file__))for x in
            (value_tickbook,value_tapetime)])


def compile_():
    tic=monotonic();f=DEST/'complete.json';p=LOCAL/'published-bars.json'
    if f.exists():data_();return
    assert not (OUT/'frozen.json').exists()
    stamps=timeline()
    details={};summary=Counter()
    for cut in stamps.tolist():
        items={}
        for label,span,report in tools(cut):
            if report is None:continue
            assert report['at']<cut
            assert all(np.isfinite(x)or np.isnan(x)for x in report['values'].values())
            report['values']={k:float(v)for k,v in report['values'].items()if np.isfinite(v)}
            items[label+'/'+span]=report
            summary[label+'/'+span]+=1
        details[str(cut)]=items
    save(p,details)
    publish(f,dict(settings=cfg(),records=sha(p),size=dict(summary),utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(summary))


@lru_cache(1)
def data_():
    f=DEST/'complete.json';p=LOCAL/'published-bars.json'
    r=read(f);assert r['settings']==cfg() and sha(p)==r['records']
    return read(p)


if __name__=='__main__':ArgumentParser().parse_args();compile_()
