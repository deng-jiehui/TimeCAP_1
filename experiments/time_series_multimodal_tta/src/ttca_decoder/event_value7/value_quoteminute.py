"""Conservative replay of broker quotes. A bar is unavailable until strictly after end + delay."""
from value_quotecache import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,cuts,datetime,UTC,ZipFile,
    PLACE,CACHE_,SYMBOLS,PROXIES,OTHER,HEADER,START,bounds,periods,file,address,mark,inventory)
from value_incrementbook import write_file
import pandas as pd
import value_quotecache

DELAY=300
CLOCKS=(DELAY,3600,DAY)
COLUMNS=('end','first','high','low','last','bid','ask','count','last_ms')
BASE=PLACE/'minutes'
PRIVATE=CACHE_/'minutes'


def aggregate(ts,bid,ask,lower,upper):
    assert ts.dtype==np.int64 and ts.shape==bid.shape==ask.shape and ts.ndim==1
    valid=(ts>=lower*1000)&(ts<upper*1000)
    order=np.flatnonzero(valid)
    usable=np.isfinite(bid)&np.isfinite(ask)&(ask>=bid)&(bid>0)
    bad=np.count_nonzero(valid&~usable)
    info=dict(all=len(ts),outside=int((~valid).sum()),bad=int(bad))
    order=order[usable[order]]
    idx=ts[order]
    info['inversions']=int((np.diff(idx)<0).sum())
    if info['inversions']:order=order[np.argsort(idx,kind='stable')]
    info['ticks']=len(order)
    if not len(order):
        return {k:np.array([],np.int64 if k in ('end','last_ms','count')else float)for k in COLUMNS},info
    ms=ts[order];stamp=ms//60000*60+60
    first=np.r_[0,np.flatnonzero(np.diff(stamp))+1]
    last=np.r_[first[1:]-1,len(ms)-1]
    mid=(bid[order]+ask[order])*.5
    v=dict(end=stamp[first],first=mid[first],high=np.maximum.reduceat(mid,first),
          low=np.minimum.reduceat(mid,first),last=mid[last],bid=bid[order[last]],
          ask=ask[order[last]],count=last-first+1,last_ms=ms[last])
    assert np.all(v['last_ms']<1000*v['end'])and np.sum(v['count'])==len(order)
    return v,info


def parse(symbol,m,metadata,cut):
    path=address(symbol,m);assert metadata['sha']==sha(path)
    lower,upper=bounds(m)
    with ZipFile(path)as z,z.open(file(symbol,m)[:-3]+'csv')as h:
        df=pd.read_csv(h,na_filter=False,dtype={'Timestamp':str,'Bid':float,'Ask':float})
    assert (df['Symbol']==symbol).all()and (df['Exness'].str.lower()=='exness').all()
    dt=df['Timestamp']
    assert dt.str.endswith('Z').all()and dt.str.len().isin([20,24]).all()
    ms=np.asarray(dt.str[:-1],dtype='datetime64[ms]').astype('int64')
    return aggregate(ms,df.Bid.to_numpy(),df.Ask.to_numpy(),lower,min(cut,upper))


def paths(symbol,m):
    return BASE/symbol/(m+'.json'),PRIVATE/symbol/(m+'.npz')


def record(symbol):return BASE/(symbol+'.json')


def config(symbol):
    return dict(code=sha(Path(__file__)),previous=sha(Path(value_quotecache.__file__)),
        source=sha(mark(symbol)),seed=SEED,inspected=symbol,clock=list(CLOCKS),end=int(max(cuts())),
        vintage='retrospective, reported transaction time, not vintage-verified')


def assemble(symbol):
    tic=monotonic();a=inventory(symbol);cfg=config(symbol)
    f=record(symbol)
    if not f.exists():
        months={};stats=Counter()
        for k,v in sorted(a['records'].items()):
            if v['status']!='stored':continue
            q,p=paths(symbol,k)
            if not q.exists():
                b,info=parse(symbol,k,v,cfg['end'])
                info['minutes']=len(b['end'])
                write_file(p,b)
                publish(q,dict(cfg=cfg,info=info,hash=sha(p)))
            x=read(q)
            assert x['cfg']==cfg and x['hash']==sha(p)
            months[k]=sha(q)
            stats.update(x['info'])
            print(utc(),symbol,k,dict(stats),round(monotonic()-tic,2),flush=True)
        publish(f,dict(cfg=cfg,months=months,summary=dict(stats),seconds=monotonic()-tic,utc=utc()))
    assert read(f)['cfg']==cfg
    print(utc(),symbol,read(f)['summary'],flush=True)


@lru_cache(8)
def bars(symbol):
    m=read(record(symbol));assert m['cfg']==config(symbol)
    values={k:[]for k in COLUMNS}
    for key,s in sorted(m['months'].items()):
        q,p=paths(symbol,key)
        assert sha(q)==s and sha(p)==read(q)['hash']
        with np.load(p,allow_pickle=False)as f:
            for k in COLUMNS:values[k].append(f[k])
    if not m['months']:return aggregate(np.array([],np.int64),*[np.array([])]*2,0,1)[0]
    d={k:np.concatenate(v)for k,v in values.items()}
    assert np.all(np.diff(d['end'])>0)and d['end'][-1]<=m['cfg']['end']
    return d


def take(a,cut,delay=DELAY,max_age=3600):
    cut=np.asarray(cut,dtype=np.int64);assert delay>=0
    ptr=np.searchsorted(a['end'],cut-delay,side='left')-1
    v=np.zeros_like(cut,float);st=np.zeros_like(cut)
    if len(a['end']):
        ix=np.maximum(0,ptr)
        ok=(ptr>=0)&(cut-delay-a['last_ms'][ix]/1000<=max_age)
        v[ok]=a['last'][ix[ok]]
        st[ok]=a['last_ms'][ix[ok]]
        assert np.all(a['end'][ix[ok]]+delay<cut[ok])
    return v,st


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('symbol',choices=SYMBOLS)
    assemble(p.parse_args().symbol)
