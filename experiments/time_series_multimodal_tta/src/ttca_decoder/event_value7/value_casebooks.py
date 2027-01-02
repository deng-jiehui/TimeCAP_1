"""Time, instrument, statement and settlement adapters for the shared experience archive."""
from value_caseweather import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book)
import value_caseweather
from value_crossmarket import FUNDS
from value_industryclock import NAMES,bars,series,LAG,HORIZON,MARK,VERSION
from value_eventrows import statistics,FIELDS,GROUP
from value_weeklyclaims import FIELD,library,REPORT
import value_industryclock,value_eventrows,value_weeklyclaims,value_crossmarket

EXCHANGE='instruments'
REPORTER='publication'
PANEL={'C1':WEATHER,'C2':EXCHANGE,'C3':REPORTER}
FUNDS_={**NAMES,**{k:v for k,v in FUNDS.items() if k!='SPY'}}
METRICS={'move':'regular session move','early':'early session move','late':'last 30 minute move',
        'middle':'30 minute move preceding the last half hour','hour':'last 60 minute move',
        'reversal':'half hour reversal','range':'intraday log price range','volume':'log share volume',
        'activity':'log share volume change from prior sessions','relative':'excess return over SPY',
        'lateedge':'last half hour excess return over SPY'}
OUTSIDE=('decline exceeding 1 percent','absolute move within 1 percent',
        'rise exceeding 1 percent','positive price move','absolute move exceeding 1 percent',
        'negative price move')
SESSION='US funds, excluding SPY as a settlement instrument. Next session versus today at equally buffered prices.'
SURVEY=('most recently published percent','previous published percent','change in percent points',
        'second change in percent points','highest of three releases','lowest of three releases',
        'age in days','last release gap in days')
NEXT=('next released percent rises','next released percent declines','next released percent above three release high',
      'next released percent below three release low','next released percent is stable')
PUBLIC='Archived US CDC weekly statements, the next comparable release within two weeks of this forecast.'


def closing(x,valid):
    v=x[:,:,3]
    ok=np.isfinite(v)&valid
    col=v.shape[1]-1-ok[:,::-1].argmax(1)
    row=np.arange(len(col))
    return np.where((col>=v.shape[1]-5)&ok[row,col],v[row,col],np.nan)


def classify(v):
    assert np.isfinite(v).all()
    return np.stack([v< -1.,abs(v)<=1.,v>1.,v>0.,abs(v)>1.,v<0.],axis=-1)


def instruments(lag):
    assert lag in DELAY
    d=series();names=list(FUNDS)
    sl=slice(0,-lag//MINUTE or None)
    time=d['times'];valid=d['ok'][:,sl]
    at=d['stamp'][:,sl][:,-1]+LAG+lag
    assert np.all(at<time)
    features=FIELDS[GROUP];assert set(features)==set(METRICS)
    spy=statistics(d['x'][names.index('SPY'),:,sl],valid,False)
    n=len(time);m=len(FUNDS_)
    x=np.full((n,m,len(features)),np.nan);ids=np.full((n,m),'',dtype='U64')
    bill=np.zeros((n,m),int);when=np.zeros_like(bill);due=when.copy()
    y=np.full((n,m,len(OUTSIDE)),-1,np.int8)
    # Causal predictors use current and older minutes. Settlements are supplied separately, never as x.
    before=stop('C2')
    for j,name in enumerate(FUNDS_):
        if name in NAMES:
            raw=bars(name)
            for k in ('times','stamp'):np.testing.assert_equal(d[k],raw[k])
            np.testing.assert_equal(d['ok'],raw['valid']);a=raw['x'][:,sl]
        else:a=d['x'][names.index(name),:,sl]
        q=statistics(a,valid,False)
        q.update(relative=q['move']-spy['move'],lateedge=q['late']-spy['late'])
        x[:,j]=np.column_stack([q[k]for k in features])
        here=np.isfinite(x[:,j]).any(1)
        when[here,j]=at[here]
        charge=(valid&np.isfinite(a[:,:,3])).sum(1)
        bill[here,j]=charge[here]
        ids[here,j]=[name+'@'+str(stamp)+'-'+str(lag)for stamp in time[here]]
        # The external outcome is a past close-to-close proxy, never an official target.
        px=closing(a[time<before],valid[time<before])
        k=np.flatnonzero((time[1:]+H<before)&here[1:]&here[:-1])
        k=k[np.isfinite(px[k])&np.isfinite(px[k+1])&(px[k]>0)&(px[k+1]>0)]
        r=100.*(px[k+1]/px[k]-1.)
        y[k,j]=classify(r)
        due[k,j]=time[k+1]+H
    return pack(ids,list(FUNDS_),[k+' '+v for k,v in FUNDS_.items()],
           [METRICS[k]for k in features],OUTSIDE,SESSION,x,time,when,bill,y,due,
           dict(measured_minutes_before_close=HORIZON+lag//MINUTE))


def releases():
    # Duplicate publication stamps or exact content identities cannot supply two independent readings.
    book=defaultdict(list);used=set()
    for d in sorted(library().values(),key=lambda v:(v['available'],v['content'])):
        for name,j in d['measurements'].items():
            token=(name,d['content'],j['digest'])
            if token in used:continue
            used.add(token)
            book[name].append((d['available'],float(j['value']),d['content']))
    for k,v in book.items():
        tally=Counter(q[0]for q in v)
        book[k]=[q for q in v if tally[q[0]]==1]
    return book


def announcement(z,t,lag,before):
    published=[v[0]+lag for v in z]
    k=int(np.searchsorted(published,t))
    if k<3 or published[k-1]<t-14*DAY or published[k-3]<t-16*7*DAY:return None
    (r,a,i),(s,b,j),(u,c,l)=z[k-3:k]
    x=[c,b,c-b,c-2*b+a,max(a,b,c),min(a,b,c),(t-u-lag)/DAY,(u-s)/DAY]
    entry=dict(x=x,id=digest([i,j,l]),available=u+lag)
    if k<len(z) and t<published[k]<before and published[k]<=t+14*DAY:
        y=z[k][1]
        entry.update(y=[y>c,y<c,y>max(a,b,c),y<min(a,b,c),y==c],due=published[k])
    return entry


def publications(lag):
    assert lag in DELAY
    a=days('C3');n=len(a);k=len(FIELD);book=releases()
    ids=np.full((n,k),'',dtype='U64');x=np.full((n,k,len(SURVEY)),np.nan)
    when=np.zeros((n,k),int);bill=when.copy();due=when.copy()
    y=np.full((n,k,len(NEXT)),-1,np.int8)
    before=stop('C3')
    for i,t in enumerate(a):
        for j,name in enumerate(FIELD):
            e=announcement(book[name],t,lag,before)
            if e is None:continue
            ids[i,j]=e['id'];when[i,j]=e['available'];x[i,j]=e['x'];bill[i,j]=3
            if 'due'in e:due[i,j]=e['due'];y[i,j]=e['y']
    return pack(ids,['series'+str(i)for i in range(k)],FIELD,SURVEY,NEXT,PUBLIC,x,a,when,bill,y,due)


def calendar(t):
    c=SPEC[t]['calendar']
    assert c in PANEL
    return c


@lru_cache(6)
def final(c,lag):
    assert lag in DELAY and c in PANEL
    if PANEL[c]==WEATHER:return value_caseweather.module(lag)
    if PANEL[c]==EXCHANGE:
        cfg=dict(source=sha(Path(__file__)),sector=sha(MARK),fund=sha(VERSION),universe=list(FUNDS_),
            modules=[sha(Path(m.__file__))for m in (value_crossmarket,value_industryclock,value_eventrows)])
        return seal(EXCHANGE,c,lag,cfg,instruments)
    return seal(REPORTER,c,lag,dict(data=sha(REPORT),reader=sha(Path(value_weeklyclaims.__file__)),
          source=sha(Path(__file__)),instruments=list(FIELD)),publications)


@lru_cache(6)
def catalog(c,lag=0):
    z=open_book(PANEL[c],lag,final(c,lag))
    assert z['due'].max()<stop(c)
    return z


def scope(t):
    c=calendar(t);z=catalog(c)
    rows=np.arange(len(z['entities']))
    if 'region'in z:
        regions=[REGIONS[k]for k in locations(t)if k in REGIONS]
        rows=rows[np.isin(z['region'],regions)]
        rows=rows[np.argsort(z['distance'][rows],kind='stable')]
    return rows


def address(t,ix,h):
    c=calendar(t);a=catalog(c,h)
    d=data(t);ts=d['times'][ix]
    pos=np.searchsorted(a['time'],ts).clip(max=len(a['time'])-1)
    valid=(ts==a['time'][pos])
    # A one-day-ahead cutoff cannot use a bulletin for an entirely different day.
    if 'duration'in a:valid&=(ts==d['start'][ix])
    return np.where(valid,pos,-1)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--calendar',choices=tuple(PANEL),nargs='+',default=list(PANEL))
    for c in p.parse_args().calendar:
        for h in DELAY:
            r=final(c,h)
            print(utc(),c,h,*(r[k]for k in ('items','delivered','settled','hits','seconds')),flush=True)
