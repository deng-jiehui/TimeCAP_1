"""Sparse five-minute archived bid paths with a common conservative availability clock."""
from value_teacherlog import (OUT,SEED,SETUP,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
     monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,MINUTE,MAX_STALE,PAUSE,MARKETS,MARKET,
     sample,fetch_price,verified,raw,parent,patch,pd,value_marketwire,value_wire)
from value_data import SEEDS,save_npz
from value_wire import YEARS
import value_teacherlog

ROOT=OUT/'field_guide/reaction'
PATH=ROOT/'quotes'
H=3600
RESOLUTION=5*MINUTE
LAG=MINUTE
WIDTH=24*H
OFFSET=np.arange(-WIDTH,1,RESOLUTION)
REGULAR={'SPXUSD':'US index intraday quotes','JPXJPY':'Tokyo index intraday quotes',
         'USDJPY':'USD JPY intraday quotes'}


def timeline():
    return np.unique(np.concatenate([data(t)['times'][data(t)['source']!='support']for t in TASKS]))


def history(symbol,cut):
    if symbol in MARKETS:
        q=[fetch_price(symbol,y)for y in YEARS]
    else:
        with patch.object(value_marketwire,'check',verified),patch.object(value_marketwire,'target',raw):
            q=[fetch_price(symbol,y)for y in YEARS]
    a=pd.concat(q)
    a=a.loc[(a.index<cut)&~a.index.duplicated(keep=False)].sort_index()
    assert a.index.is_unique and a.index.max()<cut and np.all(a.values>0)
    return a.index.to_numpy(),a.values


def panel(tape,bid,clock):
    limit=clock[:,None]+OFFSET[None,:]-LAG
    quotes,known=sample(tape,bid,limit)
    assert np.all(known<=limit)and np.all(known<clock[:,None])
    assert np.array_equal(known>0,np.isfinite(quotes))
    # Reuse of a quote across consecutive bars cannot count twice as a price movement.
    repeated=(known[:,1:]==known[:,:-1])&(known[:,1:]>0)
    assert np.all(np.diff(quotes,axis=1)[repeated]==0.)
    return quotes,known


def cfg(symbol):
    return dict(source=sha(Path(__file__)),inputs=[sha(parent(symbol,y).with_suffix('.json'))for y in YEARS],
         years=list(YEARS),ticker=symbol,label=MARKET[symbol],repeated=REGULAR.get(symbol),
         clock=sha(SETUP),lag=LAG,stale=MAX_STALE,pause=PAUSE,interval=RESOLUTION,width=WIDTH,
         helpers=[sha(Path(m.__file__))for m in (value_teacherlog,value_marketwire,value_wire)],
         seed=SEED,seeds=list(SEEDS))


def file(code):return PATH/(code+'.json')


def build(code):
    start=monotonic();f=file(code);p=f.with_suffix('.npz');config=cfg(code)
    if f.exists():load(code);return
    assert not (OUT/'frozen.json').exists()
    clock=timeline()
    ts,values=history(code,int(clock.max()))
    quotes,known=panel(ts,values,clock)
    used=(known>0).any(1)
    pack=dict(clock=clock[used],bid=quotes[used],when=known[used])
    if not p.exists():save_npz(p,**pack)
    else:
        with np.load(p,allow_pickle=False)as src:
            for k,v in pack.items():np.testing.assert_array_equal(src[k],v)
    counts=dict(total=len(clock),stored=int(used.sum()),endpoint=int(np.sum(known[:,-1]>0)))
    publish(f,dict(cfg=config,counts=counts,file=sha(p),seconds=monotonic()-start,utc=utc()))
    print(utc(),code,counts,round(monotonic()-start,2))


@lru_cache(10)
def load(code):
    f=file(code);p=f.with_suffix('.npz');m=read(f)
    assert m['cfg']==cfg(code)and m['file']==sha(p)
    with np.load(p,allow_pickle=False)as src:q=dict(src)
    assert np.all(q['when']<=q['clock'][:,None]+OFFSET[None,:]-LAG)
    return q


def aligned(code,clock):
    d=load(code);ix=np.searchsorted(d['clock'],clock)
    i=ix.clip(max=len(d['clock'])-1);ok=d['clock'][i]==clock
    return np.where(ok[:,None],d['bid'][i],np.nan),np.where(ok[:,None],d['when'][i],0)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--only',choices=list(MARKET))
    a=p.parse_args()
    for code in ([a.only]if a.only else MARKET):build(code)
