"""Timestamped, cross-market public observations. Cutoffs are supplied as UTC seconds, without target names."""
from value_data import (TASKS,PARTS,CACHE,OUT,SETUP,DAY,data,positions,monotonic,Path,np,lru_cache,
              sha,publish,read,save_npz,digest,utc,ArgumentParser)
from value_wire import check,MARKETS,YEARS,target
from zipfile import ZipFile
from io import BytesIO
import value_wire
import pandas as pd
import gzip,warnings

ROOT=OUT/'archive/price_bulletins'
VOLATILITY={'VIX9D':'S&P 500 9 day','VIX3M':'S&P 500 3 month','GVZ':'gold',
          'OVX':'oil','VXEWZ':'Brazil ETF','VXFXI':'China ETF'}
FOLDER=CACHE.parent/'stream_v1/raw'
FIELDS=('last hour return','6 hour return','12 hour return','realized volatility','range',
        'largest gain 5 minutes','largest decline 5 minutes','position in range')
MINUTE=60
PAUSE=5*MINUTE
MAX_STALE=10*MINUTE
WINDOW=12*3600
DELAY=2*DAY   # midnight UTC of trading date + 48 hours, never a same-day closing print
MAX_WAIT=5*DAY


def times():
    return np.unique(np.concatenate([data(t)['times'][positions(t,k)]for t in TASKS for k in PARTS]))


def fetch_price(code,year):
    record=check(code,year)
    assert record['status']=='ok'
    with ZipFile(target(code,year))as f,f.open(record['key'])as stream:
        frame=pd.read_csv(stream,sep=';',header=None,usecols=[0,4],names=['time','bid'])
    raw=pd.to_numeric(frame['time'].str.replace(' ','',regex=False)).to_numpy(np.int64)
    h=raw//10000%100
    m=raw//100%100
    assert (raw%100==0).all()and (h<24).all()and (m<60).all()
    day=pd.to_datetime(raw//1000000,format='%Y%m%d').to_numpy(dtype='datetime64[D]').astype(np.int64)
    # Source clock is EST without daylight savings. A record becomes usable after the stamped minute ends.
    release=day*DAY+(h+5)*3600+(m+1)*MINUTE+PAUSE
    return pd.Series(frame['bid'].astype(float).to_numpy(),index=release)


def sample(stamp,level,queries):
    assert (np.diff(stamp)>0).all()
    pos=np.searchsorted(stamp,queries,side='right')-1
    idx=pos.clip(min=0)
    seen=stamp[idx]
    flag=(pos>=0)&(queries-seen<=MAX_STALE)&(level[idx]>0)&np.isfinite(level[idx])
    assert (seen[flag]<=queries[flag]).all()
    return np.where(flag,level[idx],np.nan),np.where(flag,seen,0)


def recent(stamp,level,clock):
    query=clock[:,None]-np.arange(WINDOW,-1,-5*MINUTE)[None,:]
    prices,receipts=sample(stamp,level,query)
    diff=100*np.diff(np.log(prices),axis=1)
    enough=np.isfinite(diff).sum(1)>=50
    end=prices[:,-1]
    longest=receipts[:,-1]
    hi=np.max(np.where(np.isfinite(prices),prices,-np.inf),1)
    lo=np.min(np.where(np.isfinite(prices),prices,np.inf),1)
    with np.errstate(invalid='ignore',divide='ignore'),warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        stats=np.column_stack([100*np.log(end/prices[:,-1-i])for i in (12,72,144)]+[
            np.sqrt(np.nansum(diff**2,1)),100*np.log(hi/lo),np.nanmax(diff,1),np.nanmin(diff,1),
            np.where(hi>lo,(end-lo)/(hi-lo),np.nan)])
    active=enough&np.isfinite(end)
    assert np.all(longest[active]<=clock[active])
    return np.where(active[:,None],stats,np.nan),np.where(active,longest,0)


def quotes(code,clock):
    tape=pd.concat([fetch_price(code,y)for y in YEARS]).sort_index(kind='stable')
    # Remove ambiguous observations. Lags are computed by lookup, never interpolation.
    tape=tape.loc[~tape.index.duplicated(keep=False)]
    tape=tape.loc[tape.index<=clock.max()]
    return recent(tape.index.to_numpy(),tape.to_numpy(),clock)


def options(code,clock):
    f=FOLDER/(code+'.gz')
    note=read(f.with_suffix('.json'))
    assert note['sha256']==sha(f)and note['url'].endswith('/'+code+'_History.csv')
    df=pd.read_csv(BytesIO(gzip.decompress(f.read_bytes())))
    day=pd.to_datetime(df['DATE'],format='%m/%d/%Y').to_numpy('datetime64[D]').astype(np.int64)
    v=pd.to_numeric(df['CLOSE' if 'CLOSE'in df else code],errors='coerce').to_numpy(float)
    arrival=day*DAY+DELAY
    good=(arrival<=clock.max())&(v>0)&np.isfinite(v)
    x=pd.Series(v[good],index=arrival[good]).sort_index(kind='stable')
    x=x.loc[~x.index.duplicated(keep=False)]
    src=x.index.to_numpy()
    log=np.log(x.to_numpy())
    i=np.searchsorted(src,clock,side='right')-1
    k=np.maximum(i,5)
    valid=(i>=5)&(clock-src[k]<=MAX_WAIT)&(src[k]-src[k-5]<=12*DAY)
    assert (src[k[valid]]<=clock[valid]).all()
    out=np.column_stack((log[k],log[k]-log[k-1],log[k]-log[k-5]))
    return np.where(valid[:,None],out,np.nan),np.where(valid,src[k],0)


def mark(key):return ROOT/(key+'.json')


def settings(key):
    if key in MARKETS:
        parents=[sha(target(key,y).with_suffix('.json'))for y in YEARS]
    else:parents=[sha(FOLDER/(key+'.json'))]
    return dict(code=sha(Path(__file__)),collector=sha(Path(value_wire.__file__)),clock=sha(SETUP),
                sources=parents,release=DELAY,quote_buffer=PAUSE,maximum_age=MAX_STALE,code_name=key)


def bundle(keys):
    clock=times()
    start=monotonic()
    for key in keys:
        cfg=settings(key)
        receipt=mark(key)
        path=receipt.with_suffix('.npz')
        if receipt.exists():
            assert read(receipt)['spec']==cfg and read(receipt)['file']==sha(path)
            continue
        assert not (OUT/'frozen.json').exists()
        minute=key in MARKETS
        v,available=(quotes if minute else options)(key,clock)
        fields=FIELDS if minute else ('log implied volatility','one session change','five session change')
        assert v.shape==(len(clock),len(fields)) and np.all(available<=clock)
        assert np.array_equal(available>0,np.isfinite(v).any(1))
        datahash=save_npz(path,clock=clock,x=v,when=available,fields=fields)
        publish(receipt,dict(spec=cfg,active=int((available>0).sum()),file=datahash,
                              utc=utc(),cumulative_seconds=monotonic()-start))
        print(utc(),key,int((available>0).sum()),round(monotonic()-start,1),flush=True)


@lru_cache(32)
def instrument(key):
    path=mark(key)
    rec=read(path)
    assert rec['spec']==settings(key) and rec['file']==sha(path.with_suffix('.npz'))
    with np.load(path.with_suffix('.npz'),allow_pickle=False)as f:return dict(f)


if __name__=='__main__':
    parser=ArgumentParser()
    universe=tuple(MARKETS)+tuple(VOLATILITY)
    parser.add_argument('--keys',nargs='+',choices=universe,default=universe)
    bundle(parser.parse_args().keys)

