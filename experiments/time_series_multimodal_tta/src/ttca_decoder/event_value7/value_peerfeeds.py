"""Read comparable prints at the same timestamps, using only released data and no benchmark outcomes."""
from value_validviews import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HEADERS,OFFICES,HOUR,DELAY,
    OUTPUT,PRIVATE,COVERAGE,POINT,AREA,clock,paths,save_data,load,marker,tag)
from value_casebooks import SPEC,SURVEY,FIELD,releases
from value_industryclock import bars,NAMES,LAG,HORIZON,MARK,MINUTE
from value_fundindex import values,METRICS,GAP
from value_weeklyclaims import REPORT
import value_validviews as weather
import value_industryclock,value_casebooks,value_fundindex,value_weeklyclaims

SECTORS='sectors'
REPORTS='bulletin'
CLOCK={'C1':(POINT,AREA),'C2':(SECTORS,),'C3':(REPORTS,)}
WINDOW=60
HALF=WINDOW//2
MEASURES=('log return percent','log high to low range percent','log one plus summed price times volume',
          'realized volatility percent on adjacent minutes','close over volume weighted close log percent',
          'close position within high to low range')
ACTIVE=tuple('synchronized '+prefix+key for prefix in
            ('buffered hour ','earlier half hour ','later half hour ','later minus earlier half hour ')for key in MEASURES)
PAPER=tuple(SURVEY[:6])
MAX_AGE=14*DAY
MAX_SPAN=16*7*DAY


def sources(t):
    return CLOCK[SPEC[t]['calendar']]


def unit(t,s):
    assert s in sources(t)
    if s in (POINT,AREA):return tag(t,s)
    return s+'_'+t+'_'


def aligned(times,stamp):
    i=np.searchsorted(stamp,times)
    assert np.all(np.diff(stamp)>0)and (i<len(stamp)).all()
    np.testing.assert_equal(stamp[i],times)
    return i


def minute_windows(visible,delta):
    n=visible.shape[1]
    size=delta//MINUTE
    assert size*MINUTE==delta and n>=size+WINDOW
    return slice(n-size-WINDOW,n-size)


def quotes(t,delta):
    d=clock(t)
    cut=d['times'];codes=list(NAMES)
    physical=[];stamp=None
    for k in codes:
        r=bars(k);i=aligned(cut,r['times']);idx=minute_windows(r['valid'],delta)
        dates=r['stamp'][i,idx]
        if stamp is None:stamp=dates
        else:np.testing.assert_equal(stamp,dates)
        physical.append(np.where(r['valid'][i,idx,None],r['x'][i,idx],np.nan))
    return stamp,np.stack(physical,axis=1)


def window(price,ok):
    assert price.shape[:2]==ok.shape
    out=[]
    for k in METRICS:
        v,n,first,last=values(price,ok,k)
        # Missing ticks are not treated as the edge of an interval.
        supported=(n*2>=ok.shape[1])&(first<GAP)&(last>=ok.shape[1]-GAP)
        out.append(np.where(supported,v,np.nan))
    return np.column_stack(out)


def synchronized(x):
    """Require identical minute sets for every sector, including the sizes of any gaps."""
    assert x.ndim==4 and x.shape[2:]==(WINDOW,5)
    ok=np.isfinite(x).all((1,3))
    a=[]
    for j in range(x.shape[1]):
        total=window(x[:,j],ok)
        before=window(x[:,j,:HALF],ok[:,:HALF])
        last=window(x[:,j,HALF:],ok[:,HALF:])
        a.append(np.column_stack([total,before,last,last-before]))
    result=np.stack(a,axis=1)
    def code(portion):
        return ((ok[:,portion].astype(np.int64))@(1<<np.arange(WINDOW,dtype=np.int64)[portion]))
    left=code(slice(0,HALF));right=code(slice(HALF,None));all_=left+right
    pattern=np.repeat(np.column_stack([all_,left,right,all_]),len(METRICS),axis=1)
    return result,np.where(np.isfinite(result),pattern[:,None],0),ok


def stock(t,lag):
    z=clock(t);cut=z['times']
    stamp,price=quotes(t,lag)
    assert np.all(stamp+LAG+lag<cut[:,None])
    assert np.all(stamp[:,-1]+MINUTE*(HORIZON+1)+lag==cut)
    x,span,use=synchronized(price)
    key=list(NAMES);m=len(key)
    latest=(stamp+LAG+lag).max(1)
    exists=np.isfinite(x).any(2)
    when=np.where(exists,latest[:,None],0)
    rows=[dict(slot=i,cut=int(cut[i]),through=int(latest[i]),
           times=stamp[i,use[i]].tolist(),units=key)for i in range(len(cut))]
    evidence=np.where(exists,np.arange(1,len(cut)+1)[:,None],0)
    return dict(**z,keys=np.array(key),names=np.array([NAMES[k]+' sector ETF'for k in key]),
        first=np.array([when[exists[:,i],i].min()for i in range(m)]),central=np.zeros(m,bool),
        quantity=ACTIVE,x=x,span=span,when=when,evidence=evidence,
        rows=use.sum(1)*m,scanned=np.full(len(cut),m*WINDOW)),rows


def weekly(book,cut,lag):
    # Do not even look for the following release.
    k=int(np.searchsorted([r[0]+lag for r in book],cut))
    if k<3:return
    u=book[k-3:k]
    if u[-1][0]+lag<cut-MAX_AGE or u[0][0]+lag<cut-MAX_SPAN:return
    assert max(y[0]+lag for y in u)<cut and len({y[2]for y in u})==3
    a,b,c=[y[1]for y in u]
    return [c,b,c-b,c-2*b+a,max(a,b,c),min(a,b,c)],u


def notices(t,lag):
    z=clock(t)
    a=releases();c=z['times']
    m=len(FIELD);n=len(c)
    x=np.full((n,m,len(PAPER)),np.nan)
    when=np.zeros((n,m),np.int64);evidence=when.copy();rows=[]
    for j,series in enumerate(FIELD):
        for i,cut in enumerate(c):
            v=weekly(a[series],cut,lag)
            if v is None:continue
            measures,items=v
            x[i,j]=measures
            when[i,j]=items[-1][0]+lag
            rows.append(dict(slot=i,series=series,issues=[i[2]for i in items],
                         times=[i[0]for i in items],cut=int(cut)))
            evidence[i,j]=len(rows)
    # The populations differ. Do not subtract two different indicators even if they were issued on the same day.
    span=np.where(np.isfinite(x),np.arange(1,m+1,dtype=np.int64)[None,:,None],0)
    fst=np.array([when[:,j][when[:,j]>0].min(initial=np.iinfo('i8').max)for j in range(m)])
    return dict(**z,keys=['release'+str(i)for i in range(m)],names=FIELD,first=fst,central=np.zeros(m,bool),
        quantity=PAPER,x=x,span=span,when=when,evidence=evidence),rows


def cfg(s):
    assert s in (SECTORS,REPORTS)
    return dict(implementation=sha(Path(__file__)),seed=SEED,inputs=sha(SETUP),kind=s,lag=list(COVERAGE),
         source=sha(MARK if s==SECTORS else REPORT),measures=list(ACTIVE if s==SECTORS else PAPER),
         delay=LAG,extra=HORIZON,minutes=WINDOW,max_age=MAX_AGE,max_span=MAX_SPAN,
         modules=[sha(Path(v.__file__))for v in (weather,value_casebooks,value_fundindex,
             value_industryclock,value_weeklyclaims)])


def key(t,s,lag):return unit(t,s)+str(lag)


def check(z,v):
    for name in ('ids','start','end','times'):np.testing.assert_equal(z[name],v[name])
    assert np.all(v['when']<z['times'][:,None])
    assert np.array_equal(v['when']>0,v['evidence']>0)
    assert np.array_equal(np.isfinite(v['x']),v['span']>0)
    assert np.array_equal(np.isfinite(v['x']).any(2),v['evidence']>0)
    assert v['x'].shape==(len(z['ids']),len(v['keys']),len(v['quantity']))


def build(s):
    tic=monotonic();c=cfg(s)
    f=marker(s);summary=[];receipts={}
    for t in TASKS:
        if s not in sources(t):continue
        for lag in COVERAGE:
            tag_=key(t,s,lag)
            path,p,w=paths(tag_)
            if not path.exists():
                v,r=(stock if s==SECTORS else notices)(t,lag);a=v['x']
                check(clock(t),v)
                report=save_data(tag_,c,v,r)
                stats=dict(task=t,service=s,delay=lag,n=len(a),sources=a.shape[1],metrics=a.shape[2],
                        present=int(np.isfinite(a).any((1,2)).sum()),
                        complete=int(np.isfinite(a).all((1,2)).sum()),records=len(r))
                publish(path,dict(report,stats=stats))
            load(tag_,c)
            receipts[tag_]=sha(path);summary.append(read(path)['stats'])
            print(utc(),summary[-1],flush=True)
    if not f.exists():
        publish(f,dict(cfg=c,files=receipts,table=table(f.with_suffix('.csv'),summary),
              utc=utc(),seconds=monotonic()-tic))
    sealed=read(f)
    assert sealed['cfg']==c and sealed['files']==receipts and sealed['table']==sha(f.with_suffix('.csv'))


@lru_cache(24)
def access(t,s,lag=0):
    assert lag in COVERAGE
    c=weather.digest_cfg(s)if s in (POINT,AREA)else cfg(s)
    f=marker(s);k=key(t,s,lag)
    m=read(f)
    assert m['cfg']==c and m['files'][k]==sha(paths(k)[0])and m['table']==sha(f.with_suffix('.csv'))
    a=load(k,c);check(clock(t),a)
    return a


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',choices=[SECTORS,REPORTS])
    build(p.parse_args().source)
