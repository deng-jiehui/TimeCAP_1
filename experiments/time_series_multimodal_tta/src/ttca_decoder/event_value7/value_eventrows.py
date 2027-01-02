"""Temporal relations on public records. Selection by visible clock and published geographic tags only."""
from value_industryclock import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    re,NAMES,FUTURES,ASSETS,LAG,HORIZON,HOUR,MINUTE,bars,series,VERSION,MARK,write_file)
from value_data import SETUP,data,digest,save_npz,OUT
from value_specials import districts
from value_weathercodes import REGISTRY,observation,DONE
from value_boundarycards import manifest,packet,locations,REGIONS,POINTS,NOTE as FORECAST
from value_fundindex import ASSETS as FUNDS
from value_localnotice import district
from value_replyloss import enabled
import value_industryclock,value_boundarycards,value_weathercodes,value_specials,value_rainhours as hourly

BASE=ROOM/'relations'
STORE=REPO/'relations'
CLOCKS=(0,HOUR)
POINT='outlook'
WX='reports'
GROUP='industry'
CONTRACT='futures'
MARKET=(GROUP,CONTRACT)
SCHEMAS=(POINT,WX,*MARKET)
FIELDS={
  POINT:'distance east north age coverage reports chance peakchance low high peakamount spread temp rh '
        'peakrh rain peakrain thunder peakthunder drizzle snow peaksnow',
  WX:'distance east north age temp dewspread visibility clouds wind gust windx windy pressure '
     'spreadchange tempchange pressurechange wet1 wet3 wet6 wet24 shower thunder drizzle mixed light heavy',
  GROUP:'move early late hour middle reversal relative lateedge range volume activity',
  CONTRACT:'move early late hour middle reversal range volume activity'}
FIELDS={k:tuple(v.split())for k,v in FIELDS.items()}
LAST=30
ROLL=20
STAMP=BASE/'complete.json'


def signal(rows,n):
    out=np.full(len(rows),np.nan)
    for i in range(n,len(rows)):
        x=rows[i-n:i]
        ok=np.isfinite(x)
        if ok.sum()>=n//2:out[i]=rows[i]-np.median(x[ok])
    return out


def statistics(x,active,points):
    # Within-session differences on futures, never levels or ratios across a contract roll.
    n=len(x);j=np.arange(n)
    o,h,l,c,v=x.transpose(2,0,1)
    ok=active&np.isfinite(o+c+v)
    width=active.sum(1)
    first=ok.argmax(1);last=x.shape[1]-1-ok[:,::-1].argmax(1)
    useful=(ok.sum(1)*2>=width)&(first-active.argmax(1)<5)&(last>=x.shape[1]-5)
    def delta(a,b):
        if points:return b-a
        return 100*np.log(b/a)
    def sampled(window):
        use=ok[:,-window:];index=use.argmax(1)
        valid=(index<5)&(use.sum(1)*2>=window)
        return np.where(valid,o[j,index+x.shape[1]-window],np.nan)
    opened=o[j,first];end=c[j,last]
    early=delta(opened,sampled(2*LAST));middle=delta(sampled(2*LAST),sampled(LAST))
    late=delta(sampled(LAST),end)
    move=delta(opened,end);hour=delta(sampled(2*LAST),end)
    hi=np.where(ok,h,-np.inf).max(1);lo=np.where(ok,l,np.inf).min(1)
    span=delta(np.where(useful,lo,np.nan),np.where(useful,hi,np.nan))
    size=np.log1p(np.where(ok,v,0.).sum(1))
    vol=np.where(useful,size,np.nan)
    z=dict(move=move,early=early,late=late,hour=hour,middle=middle,reversal=late-middle,
           range=span,volume=vol,activity=signal(vol,ROLL))
    return {k:np.where(useful,a,np.nan)for k,a in z.items()}


@lru_cache(4)
def market(k,delay):
    assert k in MARKET and delay in CLOCKS
    d=series()
    m=delay//MINUTE
    sl=slice(0,-m or None)
    mask=d['ok'][:,sl]
    ref=statistics(d['x'][FUNDS.index('SPY'),:,sl],mask,False)
    at=d['stamp'][:,sl][:,-1]+LAG+delay
    assert np.all(at<d['times'])and np.all(np.diff(d['times'])>0)
    columns=[]
    for name in (NAMES if k==GROUP else FUTURES):
        a=bars(name)
        for key in ('stamp','times'):np.testing.assert_equal(a[key],d[key])
        np.testing.assert_equal(a['valid'],d['ok'])
        z=statistics(a['x'][:,sl],mask,k==CONTRACT)
        if k==GROUP:z.update(relative=z['move']-ref['move'],lateedge=z['late']-ref['late'])
        assert set(z)==set(FIELDS[k])
        columns.append(np.column_stack([z[v]for v in FIELDS[k]]))
    return d['times'],at,np.stack(columns,axis=1)


def matched(times,cuts):
    assert (np.diff(times)>0).all()
    ids=np.searchsorted(times,cuts)
    if np.any(ids>=len(times))or np.any(times[ids]!=cuts):return None
    return ids


def tape(k,clock,delay):
    if matched(series()['times'],clock)is None:return
    times,at,x=market(k,delay);q=matched(times,clock)
    i,j=np.nonzero(np.isfinite(x[q,:,0]))
    symbols=list(NAMES if k==GROUP else FUTURES)
    return i,at[q[i]],q[i]*len(symbols)+j,x[q[i],j],np.asarray(symbols)[j]


@lru_cache(3)
def forecast(service):return packet(service)


def point(t,z,delay):
    scope=locations(t)
    regions=[r for r in scope if r in REGIONS]
    if not regions:return
    out=[]
    index={(int(c),int(a),int(b)):i for i,(c,a,b)in enumerate(zip(z['times'],z['start'],z['end']))}
    assert len(index)==len(z['times'])
    for source in manifest()['receipts']:
        service=source['channel']
        if not service.startswith('PFM')or 'NWS/'+service[3:]not in regions:continue
        for j,r in enumerate(forecast(service)):
            if r['lag']!=delay:continue
            i=index.get((r['cut'],r['start'],r['end']))
            if i is None:continue
            assert r['region']in scope and r['kind']==POINTS and r['at']<r['cut']
            f=r['fields'];a,b=r['x'];east,north=f['dx'],f['dy']
            x=[np.hypot(east,north),east,north,(r['cut']-r['at']+delay)/HOUR,
               f['overlap'],f['points'],a[0],b[0],a[1],a[2],b[2],a[3],a[4],a[5],b[5],
               a[6],b[6],a[7],b[7],a[8],a[9],b[9]]
            out.append((i,r['at'],j,x,r['unit']))
    if out:return tuple(np.array(v)for v in zip(*out))


@lru_cache(1)
def stations():return dict(districts())


def weather(t,z,delay):
    city=district(t)
    if city is None:return
    ix=[];posted=[];tags=[];readings=[];title=[]
    h=delay//HOUR
    for code,d in stations()[city].items():
        a=hourly.load(code);b=observation(code)
        np.testing.assert_equal(a['times'],b['clock'])
        j=matched(a['times'],z['times'])
        assert j is not None
        values,at=hourly.summary(a,h)
        ok=at[j]>0
        i=np.flatnonzero(ok);r=j[i]
        x=b['x'][r,h,:];before=b['x'][r,h+3,:]
        dist=d['range_km'];az=np.radians(d['bearing'])
        def col(v):return np.full(len(r),v)
        diff=x-before
        def readout(w,k):return values[r,hourly.WINDOWS.index(w)*len(hourly.TERMS)+k]
        v=[col(dist),col(dist*np.sin(az)),col(dist*np.cos(az)),(a['times'][r]-at[r]+delay)/HOUR,
            x[:,9],x[:,10],x[:,7],x[:,8],x[:,12],x[:,13],x[:,14],x[:,15],x[:,11],
            diff[:,10],diff[:,9],diff[:,11],*[readout(w,0)for w in (1,3,6,24)],
            *[readout(6,k)for k in (6,5,4,3,1,2)]]
        ix.append(i);posted.append(at[r]);tags.append(r);readings.append(np.column_stack(v))
        title.append(np.full(len(r),'K'+code))
    return tuple(np.concatenate(v)for v in (ix,posted,tags,readings,title))


def encode(k,cuts,u):
    i,when,j,x,titles=u
    assert len(i)==len(when)==len(j)==len(titles)and x.shape==(len(i),len(FIELDS[k]))
    assert np.all(np.isfinite(x)|np.isnan(x))and len(i)>0
    assert np.all((i>=0)&(i<len(cuts)))and np.all((when>0)&(when<cuts[i]))
    q=np.lexsort((titles,i))
    assert not np.any((np.diff(i[q])==0)&(titles[q][1:]==titles[q][:-1]))
    return dict(row=i[q],at=when[q],position=j[q],x=x[q],name=titles[q],
                offset=np.r_[0,np.cumsum(np.bincount(i,minlength=len(cuts)))])


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),clock=sha(SETUP),
       feeds=[sha(m)for m in (MARK,VERSION,FORECAST,REGISTRY,DONE,hourly.LEDGER)],
       scripts=[sha(Path(m.__file__))for m in (value_industryclock,value_boundarycards,
                       value_weathercodes,value_specials,hourly)],columns=digest(FIELDS),delays=list(CLOCKS))


def path(t,k,lag):return STORE/f'{t}_{k}_{lag}.npz'


def build(t,k,z,delay):
    if k==POINT:return point(t,z,delay)
    if k==WX:return weather(t,z,delay)
    if k in MARKET:return tape(k,z['times'],delay)
    raise KeyError(k)


def run():
    tic=monotonic();cfg=config()
    if STAMP.exists():manifest_();return
    rows=[];files={}
    for t in TASKS:
        z=data(t)
        for k in SCHEMAS:
            for lag in CLOCKS:
                p=path(t,k,lag);receipt=BASE/p.with_suffix('.json').name
                if not receipt.exists():
                    u=build(t,k,z,lag)
                    if u is None:continue
                    a=encode(k,z['times'],u)
                    write_file(p,a)
                    r=dict(t=t,channel=k,delay=lag,size=len(z['times']),count=len(a['row']),
                           covered=int(np.sum(np.diff(a['offset'])>0)),distinct=len(np.unique(a['name'])))
                    publish(receipt,dict(spec=cfg,file=sha(p),summary=r))
                d=read(receipt)
                assert d['spec']==cfg and d['file']==sha(p)
                rows.append(d['summary']);files[p.name]=sha(receipt)
        print(utc(),t,len(rows),round(monotonic()-tic,1),flush=True)
    publish(STAMP,dict(spec=cfg,files=files,counts=table(STAMP.with_suffix('.csv'),rows),utc=utc(),
           seconds=monotonic()-tic))


@lru_cache(1)
def manifest_():
    m=read(STAMP)
    assert m['spec']==config()and m['counts']==sha(STAMP.with_suffix('.csv'))
    return m['files']


@lru_cache(64)
def dataset(t,k,delay=0):
    p=path(t,k,delay)
    if p.name not in manifest_():return None
    f=BASE/p.with_suffix('.json').name
    assert manifest_()[p.name]==sha(f)and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as r:return dict(r)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
