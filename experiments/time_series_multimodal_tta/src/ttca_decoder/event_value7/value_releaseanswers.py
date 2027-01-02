"""Independent books requested by earlier failed queries. No feedback or scoring at ingestion."""
from value_positionfiles import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
         np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,save_npz,ROOM,REPO,re)
from value_replybank import (ABOUT,offer,responses,mark as previous,header,TURN,LAGS,
       ISSUED,ASSET,OBSERVED,DERIVATIVE,TAG,ASSETS,HORIZON,FUNDS,MINUTE,US_LAG,FUNDCOL,
       exchange,session_stats,trade,prices,FUTURE,EXTRA,SCALE,UNIT)
from value_replyloss import (enabled,prior,write_file,EARLY,TRAIN,PHASES,CLOSE,FIRST_PASS)
import value_positionledger as report
import value_rainhours as hour
import value_replybank

OUTPUT=ROOM/'answers'
CATALOG=OUTPUT/'inventory.json'
INTERVAL=30
BINS='interval'
TAPE='short'
SERIES='joint'
WEEKLY='weekly'
SGX_FIELDS=('change of open interest in contracts','change of settlement in points',
            'log change of open interest plus one','log change of settlement',
            'signed agreement of changes','product of log changes')


def inventory(t):
    if not enabled(t):return []
    ls=[]
    for f in offer()[t]:
        kind=f['kind'];obj=f['instrument']
        if kind==OBSERVED:
            assert obj.startswith('K')and obj[1:]in hour.check()['files']
            ls.append(header('metar_'+obj,BINS,obj,f'{obj} METAR and SPECI. Rolling hourly bins '
                     'with one or more reports of each type. Observations end 30 minutes before cutoff. '
                     'Not elapsed rain time or an amount.',hour.COLUMNS))
        if kind==ASSET:
            ls.append(header(f'fund{INTERVAL}_'+obj,TAPE,obj,f'{obj} {FUNDS[obj]} last {INTERVAL} '
                 f'minutes ending {HORIZON} minutes before close. Correlation uses log1p of volume and '
                 'intra-minute log returns. Observed trades only.',FUNDCOL))
        if kind==DERIVATIVE:
            ls.append(header('sgx_pair',SERIES,obj,FUTURE+' joint changes, latest two available daily '
                 'reports for the same contract by latest session volume. No intraday change.',SGX_FIELDS))
    if any(r['kind']==ASSET for r in offer()[t]):
        for k,name in report.NAMES.items():
            ls.append(header('tff_'+k,WEEKLY,k,report.AGENCY+' '+name+' weekly only. No settlement '
                     'or intraday prices. Published positions by participant group.',report.MEASURES))
    return ls


def spec():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),previous=sha(ABOUT),
          screen=sha(FIRST_PASS),prices=sha(report.METADATA),weather=sha(hour.LEDGER),
          components=[sha(Path(m.__file__))for m in (report,hour,value_replybank)])


def setup():
    if CATALOG.exists():catalog();return
    tic=monotonic()
    d={t:inventory(t)for t in TASKS}
    for v in d.values():assert len(v)==len({r['key']for r in v})
    publish(CATALOG,dict(spec=spec(),catalog=d,digest=digest(d),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def catalog():
    m=read(CATALOG)
    assert spec()==m['spec']and digest(m['catalog'])==m['digest']
    return m['catalog']


def daily(q):
    a=q['left'];b=q['right']
    assert a['series']==b['series']==q['contract']
    ds=b['settle']-a['settle'];di=b['interest']-a['interest']
    s=np.log(b['settle']/a['settle'])
    i=np.log1p(b['interest'])-np.log1p(a['interest'])
    return np.array([di,ds,i,s,np.sign(ds)*np.sign(di),i*s])


def rows(keys,cuts):
    i=np.searchsorted(keys,cuts)
    np.testing.assert_array_equal(keys[i],cuts)
    return i


def measure(r,cuts,extra):
    assert extra in LAGS
    kind=r['kind'];obj=r['instrument']
    if kind==BINS:
        src=hour.load(obj[1:]);j=rows(src['times'],cuts)
        y,a=hour.summary(src,extra//hour.HOUR)
        # Times here include the extra transmission delay.
        return y[j],a[j],j
    if kind==TAPE:
        src=exchange();j=rows(src['times'],cuts)
        u=extra//MINUTE
        h=slice(-u-INTERVAL,-u or None)
        x=src['x'][ASSETS.index(obj),j][:,h]
        v=src['ok'][j,h]
        stamp=src['stamp'][j,h]
        assert x.shape[1]==INTERVAL
        return session_stats(x,v),stamp[:,-1]+US_LAG+extra,j
    if kind==SERIES:
        out=np.full((len(cuts),len(SGX_FIELDS)),np.nan)
        a=np.zeros(len(cuts),int);j=np.full(len(cuts),-1,int)
        for i,c in enumerate(cuts):
            q=trade(prices(),int(c),extra)
            if q is None:continue
            out[i]=daily(q);a[i]=q['time'];j[i]=q['last']
        return out,a,j
    if kind==WEEKLY:
        return report.align(report.load()[obj],cuts,report.SENSITIVITY if extra else report.PRIMARY)
    raise KeyError(kind)


def check(x,at,src,times):
    assert (np.isfinite(x)|np.isnan(x)).all()
    ok=np.isfinite(x).any(axis=1)
    assert np.all(at[ok]>0)and np.all(at[ok]<times[ok])and np.all(src[ok]>=0)
    return ok


def snapshot(t,stage,lag):
    d=responses(t,stage,lag)
    z=prior(t,stage)
    for key in ('ids','ix','times'):np.testing.assert_array_equal(d[key],z[key])
    ts=z['times']
    fields=[];a=[];position=[];offs=[0];records=[]
    for r in catalog()[t]:
        x,at,src=measure(r,ts,lag)
        assert x.shape==(len(ts),len(r['columns']))
        hit=check(x,at,src,ts)
        if r['kind']==SERIES:
            k=next(i for i,v in enumerate(offer()[t])if v['kind']==DERIVATIVE)
            p=d['offset'][k]
            np.testing.assert_array_equal(src,d['source'][:,k])
            np.testing.assert_allclose(x[:,2:4],d['x'][:,[p+4,p]],rtol=1.e-9,atol=1.e-12)
        fields.append(x);a.append(np.where(hit,at,0));position.append(np.where(hit,src,-1))
        offs.append(offs[-1]+len(r['columns']))
        records.append(dict(task=t,key=r['key'],type=r['kind'],n=len(ts),hit=int(hit.sum()),
               complete=int(np.isfinite(x).all(1).sum()),columns=len(r['columns'])))
    def stack(arr,dtype):
        return np.column_stack(arr)if arr else np.empty((len(ts),0),dtype)
    return dict(x=stack(fields,float),available=stack(a,int),position=stack(position,int),
        offset=np.array(offs),ids=d['ids'],ix=d['ix'],times=ts),records


def path(t,s,lag):return OUTPUT/s/str(lag)/(t+'.json')


def mark(s,lag):return path('complete',s,lag)


def config(s,lag):
    return dict(spec=sha(CATALOG),clock=sha(previous(s,lag)),stage=s,lag=lag,
                code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS))


def run(s,lag):
    tic=monotonic();setup();m=mark(s,lag);cfg=config(s,lag)
    if m.exists():validated(s,lag);return
    rows_=[];files={}
    for t in TASKS:
        f=path(t,s,lag);a=f.with_suffix('.npz')
        if not f.exists():
            values,stats=snapshot(t,s,lag)
            write_file(a,values)
            publish(f,dict(spec=cfg,file=sha(a),summary=stats))
        d=read(f);assert d['spec']==cfg and d['file']==sha(a)
        rows_+=d['summary'];files[t]=sha(f)
        print(utc(),t,s,lag,len(d['summary']),round(monotonic()-tic,1),flush=True)
    publish(m,dict(spec=cfg,files=files,summary=table(m.with_suffix('.csv'),rows_),
                   utc=utc(),seconds=monotonic()-tic))


@lru_cache(8)
def validated(s,lag):
    m=mark(s,lag);d=read(m)
    assert d['spec']==config(s,lag)and d['summary']==sha(m.with_suffix('.csv'))
    return d


@lru_cache(56)
def values(t,s,lag=0):
    f=path(t,s,lag);p=f.with_suffix('.npz')
    assert sha(f)==validated(s,lag)['files'][t]and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=(*TURN,'development'))
    parser.add_argument('--lag',type=int,choices=LAGS,default=0)
    a=parser.parse_args()
    if a.stage=='development':
        assert a.lag==0
        for s in (EARLY,TRAIN,CLOSE):run(s,0)
        run(CLOSE,EXTRA)
    else:run(a.stage,a.lag)
