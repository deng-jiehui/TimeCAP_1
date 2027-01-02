"""Keep BOTH exact twelve-hour periods of a twenty-four-hour request."""
from value_periodfacts import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP,
    POINTS,OBSERVER,SCALE,LEVELS,amount,covered,summary,manifest,packet,NOTE,BUFFER,catalog,
    SIGN,SKY,NATURE,DURATION,PERIODS,AGGREGATES,BODY,STATS,KEYS,packet_,data,LOCK,verified_values)
import value_periodfacts,value_pointshelf

MARK=ZONE/'exact.json'
NAMES=tuple(p+'_'+k for p in PERIODS for k in BODY)+KEYS[len(BODY):]


def halves(periods,lo,hi):
    assert hi-lo==2*DURATION
    a=np.full((2,len(BODY)),np.nan)
    for j,start in enumerate((lo,lo+DURATION)):
        part=[d for x,y,d in periods if x==start and y==start+DURATION and set(SCALE[:2])<=set(d)]
        if len(part)!=1:continue
        s=part[0]
        p,q=map(amount,[s[SCALE[0]],s[SCALE[1]]])
        if p is None or q is None or p[0]!=p[1]:continue
        a[j]=[p[0],q[0],q[1],q[1]-q[0]]
    return a


def history(k):
    m=packet_(k)
    known=set(zip(m['uid'].tolist(),(m['at']-m['lag']).tolist()))
    source={}
    for r in catalog(k):
        key=r['hash'],r['available']
        if key not in known:continue
        if key in source:assert source[key]==r['periods']
        source[key]=r['periods']
    assert set(source)==known
    n=len(m['uid'])
    readings=np.full((n,2,len(BODY)),np.nan)
    assigned=np.full((n,2),False)
    for j,r in enumerate(packet(k)):
        assert r['uid']==m['uid'][j]and r['at']==m['at'][j]
        a,b=r['start'],r['end']
        q=halves(source[r['uid'],r['at']-r['lag']],a,b)
        # An independent check on the original summary identifying both period values.
        if np.isfinite(q).all():
            aggregate=np.stack([q.mean(0),q.max(0)])
            assert np.max(np.abs(aggregate-np.array(r['x'])[:,:len(BODY)]))<1.e-9
        readings[j]=q
        assigned[j]=np.isfinite(q).all(1)
    return dict(x=readings.reshape(n,-1),valid=assigned)


def path(k):return KEEP/(k+'_intervals.npz')


def spec():
    return dict(seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),manifest=sha(SIGN),names=list(NAMES),
              modules=[sha(Path(m.__file__))for m in (value_periodfacts,value_pointshelf)])


def produce():
    tic=monotonic()
    if not MARK.exists():
        config=spec();files={};rows=[]
        for k in read(SIGN)['files']:
            f=ZONE/(k+'_intervals.json')
            if not f.exists():
                d=history(k)
                write_file(path(k),d)
                counts=[]
                r=packet_(k)
                for lag in CLOCKS:
                    g=r['lag']==lag
                    valid=d['valid'][g]
                    complete=valid.all(1)&np.isfinite(r['x'][g,len(BODY):]).all(1)
                    counts.append(dict(product=k,lag=lag,n=int(g.sum()),paired=int(valid.all(1).sum()),
                            together=int(complete.sum())))
                publish(f,dict(cfg=config,counts=counts,cache=sha(path(k))))
            m=read(f)
            assert m['cfg']==config and m['cache']==sha(path(k))
            rows+=m['counts']
            files[k]=sha(f)
            print(utc(),k,rows[-2],round(monotonic()-tic,2),flush=True)
        publish(MARK,dict(cfg=config,summary=table(MARK.with_suffix('.csv'),rows),files=files,
             utc=utc(),seconds=monotonic()-tic))
    r=read(MARK)
    assert r['cfg']==spec()and r['summary']==sha(MARK.with_suffix('.csv'))
    return r


@lru_cache(4)
def archive(k):
    f=ZONE/(k+'_intervals.json')
    assert MARK.exists()and sha(f)==produce()['files'][k]and sha(path(k))==read(f)['cache']
    with np.load(path(k),allow_pickle=False)as r:return r['x']


def values(t,lag):
    a=verified_values(t,lag)
    if a is None:return
    r=get(t,POINT,lag)
    names=np.array([v.split()[0]for v in r['name']])
    b=np.full((len(names),2*len(BODY)),np.nan)
    for name in np.unique(names):
        rows=names==name
        b[rows]=archive(name)[r['position'][rows]]
    return np.column_stack([b,a[:,len(BODY):]])


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),produce()['seconds'])
