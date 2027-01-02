"""Open an exact cash-index lookup beside industry instruments. Share the exact same reporting minutes."""
from value_peerfeeds import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,sources,clock,paths,save_data,load,marker,check,
    aligned,minute_windows,quotes,METRICS,GAP,ACTIVE,LAG,MINUTE,HORIZON,WINDOW,HALF,NAMES,values)
from value_cashclock import VINTAGE,cash,INDEX,ALLOWED
from value_industryclock import MARK
import value_cashclock,value_industryclock,value_peerfeeds,value_fundindex
SERVICE='benchmarks'
UNITS=tuple(NAMES)+(INDEX,)
DESCRIPTIONS=tuple(NAMES[i]+' sector ETF'for i in NAMES)+('S&P 500 US cash stock index',)
FIELDS=[x for j,x in enumerate(ACTIVE)if METRICS[j%len(METRICS)]in ALLOWED]


def read_sector(price,ok):
    out=[]
    for k in METRICS:
        if k not in ALLOWED:continue
        v,n,first,last=values(price,ok,k)
        enough=(n*2>=ok.shape[1])&(first<GAP)&(last>=ok.shape[1]-GAP)
        out.append(np.where(enough,v,np.nan))
    return np.column_stack(out)


def shared(price,trade,mask):
    n,m,q,d=price.shape
    assert d==5 and q==WINDOW and trade.shape==(n,q,4)and mask.shape==(n,q)
    ok=mask&np.isfinite(trade).all(2)&np.isfinite(price).all((1,3))
    p=np.concatenate([trade,np.full((n,q,1),np.nan)],axis=-1)
    assert set(ALLOWED)=={'return','range','volatility','location'}
    all_=[]
    for item in [price[:,j]for j in range(m)]+[p]:
        whole=read_sector(item,ok)
        left=read_sector(item[:,:HALF],ok[:,:HALF])
        right=read_sector(item[:,HALF:],ok[:,HALF:])
        all_.append(np.column_stack([whole,left,right,right-left]))
    x=np.stack(all_,1)
    ticks=1<<np.arange(q,dtype=np.int64)
    hour=ok.astype(np.int64)@ticks
    before=ok[:,:HALF].astype(np.int64)@ticks[:HALF]
    after=ok[:,HALF:].astype(np.int64)@ticks[HALF:]
    span=np.repeat(np.column_stack([hour,before,after,hour]),len(ALLOWED),axis=1)
    return x,np.where(np.isfinite(x),span[:,None,:],0),ok


def synchronized(t,lag):
    z=clock(t);cut=z['times']
    raw=cash();stamp,price=quotes(t,lag)
    row=aligned(cut,raw['times']);j=minute_windows(raw['ok'],lag)
    np.testing.assert_equal(raw['stamp'][row,j],stamp)
    assert np.all(stamp+LAG+lag<cut[:,None])
    assert np.all(stamp[:,-1]+MINUTE*(HORIZON+1)+lag==cut)
    trade=raw['x'][row,j]
    x,w,use=shared(price,trade,raw['ok'][row,j])
    exists=np.isfinite(x).any(2)
    latest=(stamp+LAG+lag).max(1)
    when=np.where(exists,latest[:,None],0)
    evidence=np.where(exists,np.arange(1,len(cut)+1)[:,None],0)
    first=np.where(exists,when,np.iinfo(np.int64).max).min(0)
    rows=[dict(slot=i,cut=int(cut[i]),through=int(latest[i]),units=list(UNITS),times=stamp[i,use[i]].tolist())
          for i in range(len(cut))]
    return dict(**z,keys=list(UNITS),names=list(DESCRIPTIONS),first=first,
          central=np.zeros(len(UNITS),bool),quantity=FIELDS,x=x,span=w,when=when,evidence=evidence,
          counts=use.sum(1),lost=(np.isfinite(price).all((1,3))&~use).sum(1)),rows


def cfg():
    return dict(seed=SEED,seeds=list(SEEDS),horizon=HORIZON,lag=LAG,lags=list(COVERAGE),inputs=sha(SETUP),
         sources=[sha(VINTAGE),sha(MARK)],units=list(UNITS),measures=FIELDS,impl=sha(Path(__file__)),
         code=[sha(Path(m.__file__))for m in (value_industryclock,value_fundindex,value_cashclock,value_peerfeeds)])


def key(t,lag):return SERVICE+'_'+t+'_'+str(lag)


def build():
    tic=monotonic();c=cfg();f=marker(SERVICE)
    rows=[];files={}
    for t in TASKS:
        if SECTORS not in sources(t):continue
        for lag in COVERAGE:
            tag_=key(t,lag);p,_,_=paths(tag_)
            if not p.exists():
                a,r=synchronized(t,lag)
                check(clock(t),a)
                stats=dict(task=t,lag=lag,n=len(r),available=int(np.isfinite(a['x']).any((1,2)).sum()),
                     complete=int(np.isfinite(a['x']).all((1,2)).sum()),minimum=int(min(a['counts'])),
                     full=int((a['counts']==WINDOW).sum()),fewer=int((a['lost']>0).sum()),lost=int(a['lost'].sum()))
                publish(p,dict(save_data(tag_,c,a,r),stats=stats))
            load(tag_,c)
            rows.append(read(p)['stats']);files[tag_]=sha(p)
            print(utc(),rows[-1],flush=True)
    if not f.exists():
        publish(f,dict(cfg=c,files=files,table=table(f.with_suffix('.csv'),rows),
                       seconds=monotonic()-tic,utc=utc()))
    a=read(f);assert a['cfg']==c and a['files']==files and a['table']==sha(f.with_suffix('.csv'))


def access(t,lag=0):
    assert lag in COVERAGE
    f=marker(SERVICE);key_=key(t,lag);m=read(f)
    assert m['cfg']==cfg()and m['files'][key_]==sha(paths(key_)[0])and m['table']==sha(f.with_suffix('.csv'))
    a=load(key_,cfg());check(clock(t),a)
    return a


if __name__=='__main__':
    ArgumentParser(description=__doc__).parse_args()
    build()
