"""Recover full forecast periods and valid snapshot times, without catalog-wide normalisation."""
from value_clockfacts import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP)
from value_boundarycards import (POINTS,OBSERVER,SCALE,LEVELS,amount,covered,summary,manifest,
      packet,NOTE,BUFFER,catalog)
from value_pointshelf import INDEX,verified
from value_eventjoin import data,LOCK
import value_boundarycards,value_pointshelf,value_eventjoin
import json

SIGN=ZONE/'periods.json'
SKY=('temperature','humidity','rain','thunder','drizzle','frozen')
NATURE=('air temperature F','relative humidity percent','rain or rain shower code',
         'thunderstorm code','drizzle or sprinkle code','snow or ice code')
DURATION=12*HOUR
PERIODS=('first','last')
AGGREGATES=('average','maximum')
BODY=('pop','floor','ceiling','interval')
STATS=('12h measurable precipitation probability (%)','12h low total inches','12h high total inches',
        '12h precipitation interval width in inches')
KEYS=(*BODY,*(p+'_'+a+'_'+k for p in PERIODS for a in AGGREGATES for k in SKY))


def exact(x,lo,hi):
    assert hi-lo==DAY
    pairs=x['interval'];u,v=map(np.array,x['groups'])
    assert len(v)==len(x['ticks'])and v.shape[1]==len(SKY)
    anchor=np.array([i for i,(a,b,c)in enumerate(pairs)if lo<=a and b<=hi and c==DURATION],int)
    sub=u[anchor]
    # The entire 12h period has to fit. With multiple full periods do not guess which one is intended.
    exact_time=pairs[anchor[0]][0]if len(anchor)==1 else -1
    parts=[sub[0]if len(anchor)==1 else np.full(len(BODY),np.nan)]
    ticks=np.asarray(x['ticks'])
    assert np.all(np.diff(ticks)>0)and np.all((ticks>=lo)&(ticks<hi))
    support=[]
    for a in (lo,lo+DURATION):
        group=(ticks>=a)&(ticks<a+DURATION)
        use=v[group]
        support.append(len(use))
        # A missing forecast snapshot cannot be read as a clear sky.
        if group.sum()==4 and np.all(np.diff(ticks[group])==3*HOUR):
            parts.extend((use.mean(0),use.max(0)))
        else:parts.extend([np.full(len(SKY),np.nan)]*2)
    return np.concatenate(parts),exact_time,support


def one(r,source):
    assert r['kind']==POINTS and r['start']>=r['cut']>r['at']
    assert r['uid']==source['hash']and r['unit']==r['product']+' '+source['station']
    assert r['at']==source['available']+r['lag']and source['received']<=source['issued']
    assert r['body']==source['body']
    a,b=r['start'],r['end']
    x=covered(source,a,b)
    assert x['ticks']==r['snapshots']and x['interval']==r['coverage']
    np.testing.assert_allclose(summary(x),r['x'],rtol=1e-12,atol=0.)
    return exact(x,a,b)


def index_of(r):
    return (r['uid'],r['at']-r['lag'],r['name'])


def catalogued(service):
    rows=packet(service)
    n=len(rows)
    assert all(v['product']==service for v in rows)
    lookup=defaultdict(list)
    for i,r in enumerate(rows):lookup[index_of(r)].append(i)
    x=np.full((n,len(KEYS)),np.nan)
    begins=np.full(n,-1,'i8');ticks=np.zeros((n,2),int)
    todo=set(range(n))
    for v in catalog(service):
        for i in lookup.pop((v['hash'],v['available'],v['station']),[]):
            x[i],begins[i],ticks[i]=one(rows[i],v)
            todo.remove(i)
    assert not todo and not lookup
    cols={k:np.array([r[k]for r in rows])for k in ('cut','at','start','end','lag','unit','uid')}
    assert np.all(cols['at']<cols['cut'])
    valid=begins!=-1
    assert np.array_equal(valid,np.isfinite(x[:,0]))
    assert np.all(cols['start'][valid]<=begins[valid])and np.all(begins[valid]+DURATION<=cols['end'][valid])
    return cols|dict(x=x,begins=begins,ticks=ticks)


def spec():
    return dict(seed=SEED,seeds=list(SEEDS),fields=list(KEYS),body=sha(NOTE),sources=sha(INDEX),
            relations=sha(LOCK),code=sha(Path(__file__)),
            modules=[sha(Path(m.__file__))for m in (value_pointshelf,value_boundarycards,value_eventjoin)])


def path(k):return KEEP/(k+'_periods.npz')


def produce():
    start=monotonic()
    if not SIGN.exists():
        cfg=spec()
        verified()
        files={};log=[]
        for s in manifest()['receipts']:
            k=s['channel']
            if not k.startswith('PFM'):continue
            f=ZONE/(k+'_periods.json')
            if not f.exists():
                tic=monotonic()
                r=catalogued(k)
                write_file(path(k),r)
                summary_=[]
                for lag in CLOCKS:
                    yes=r['lag']==lag
                    ok=np.isfinite(r['x'][yes]);l=len(BODY)
                    summary_.append(dict(product=k,lag=lag,rows=int(yes.sum()),full_period=int(ok[:,0].sum()),
                        first=int(ok[:,l].sum()),second=int(ok[:,-1].sum()),both=int(ok[:,l:].all(1).sum()),
                        distinct=int(len(np.unique(r['uid'][yes])))))
                publish(f,dict(cfg=cfg,records=summary_,cache=sha(path(k)),sec=monotonic()-tic))
            d=read(f)
            assert d['cfg']==cfg and d['cache']==sha(path(k))
            files[k]=sha(f)
            log.extend(d['records'])
            print(utc(),k,d['records'][0],round(monotonic()-start,2),flush=True)
        publish(SIGN,dict(cfg=cfg,summary=table(SIGN.with_suffix('.csv'),log),files=files,
             utc=utc(),seconds=monotonic()-start))
    r=read(SIGN)
    assert r['cfg']==spec()and r['summary']==sha(SIGN.with_suffix('.csv'))
    return r


@lru_cache(4)
def packet_(k):
    assert SIGN.exists()
    p=ZONE/(k+'_periods.json')
    assert sha(p)==produce()['files'][k]and read(p)['cache']==sha(path(k))
    with np.load(path(k),allow_pickle=False)as a:return dict(a)


def verified_values(t,lag):
    r=get(t,POINT,lag)
    if r is None:return
    names=np.array([v.split()[0]for v in r['name']])
    d=data(t)
    x=np.full((len(names),len(KEYS)),np.nan)
    for name in np.unique(names):
        a=packet_(name)
        i=names==name;j=r['position'][i];b=r['row'][i]
        assert np.all(a['lag'][j]==lag)
        for col,tgt in (('at','at'),('unit','name')):np.testing.assert_array_equal(a[col][j],r[tgt][i])
        for col,tgt in (('cut','times'),('start','start'),('end','end')):
            np.testing.assert_array_equal(a[col][j],d[tgt][b])
        x[i]=a['x'][j]
    return x


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),produce()['seconds'])
