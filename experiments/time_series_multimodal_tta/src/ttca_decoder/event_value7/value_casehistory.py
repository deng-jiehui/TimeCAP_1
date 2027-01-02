"""Retrieve old, settled external cases, never benchmark labels or the current proxy outcome.
One setting uses three semantic cues. The strongest automated alternative may learn three on its own.
"""
from value_caseindex import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,LATE,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,ROUND,RANGE,MOTIVE,plan,jobs_path,
    done_path,clean,intro,compose,prepare,report,OUTPUT,INDEX,AUTO,ECHO,embed,resolve,links)
import value_caseweather
import value_casebooks,value_casequestions,value_incrementask,value_singletest
from value_actionloss import UNIT
import value_caseindex,scipy.stats

K=UNIT
ROOT=DESK/'neighbors'
SHELF=HOME/'neighbors'
SMART='learned'
MEASURED='matched'
CURRENT='current'
LATEST='last'
WRONG='false'
KEYS=(MEASURED,CURRENT,LATEST,WRONG)


def identify(e,v,fields=()):
    features=tuple(sorted(int(f)for f in fields))
    assert len(set(features))==len(features)and len(features)in (0,RANGE)
    assert min(e,v,*features)>=0
    return (int(e),int(v),features)


def key(r):return identify(r['entity'],r['outcome'],r['features'])


def machine(t):
    z=catalog(calendar(t))
    return [identify(e,v)for e in scope(t)for v in range(z['y'].shape[-1])]


def metadata_(c,j):
    z=catalog(c);e,v,cols=j
    return dict(id=z['entities'][e],outcome=z['consequences'][v],
                observable=', '.join(z['observables'][list(cols)])if cols else SMART)


def empirical(x,u):
    """Rank in the past archive only. Midranks retain ties, absence is not a small reading."""
    n=len(x);values=[]
    for j in range(x.shape[1]):
        a=np.sort(x[np.isfinite(x[:,j]),j])
        b=np.concatenate([x[:,j],u[:,j]])
        if not len(a):values.append(np.full(len(b),np.nan));continue
        values.append(np.where(np.isfinite(b),(a.searchsorted(b,'left')+a.searchsorted(b,'right'))/(2.*len(a)),np.nan))
    a=np.column_stack(values)
    return a[:n],a[n:]


def best_terms(x,y):
    out=[]
    for j in range(x.shape[1]):
        ok=np.isfinite(x[:,j])
        if ok.sum()<K or np.ptp(y[ok])==0 or np.ptp(x[ok,j])==0:out.append(-1.);continue
        x0=x[ok,j]-x[ok,j].mean();y0=y[ok]-y[ok].mean()
        out.append(abs(x0@y0)/np.sqrt((x0@x0)*(y0@y0))*np.sqrt(ok.mean()))
    return np.sort(np.argsort(-np.asarray(out),kind='stable')[:RANGE])


def unique_past(z,e,before):
    v=z['due'][:,e]
    a=np.flatnonzero((v>0)&(v<before))
    # Re-reading an unchanged release on two consecutive dates does not yield a second settled analogy.
    _,ix=np.unique(z['ids'][a,e],return_index=True)
    a=a[np.sort(ix)]
    assert (z['when'][a,e]<z['time'][a]).all()and (z['time'][a]<v[a]).all()
    return a


def retrieve(x,u,order):
    # A stable sort puts the more recent eligible date first on exact distance ties.
    good=np.flatnonzero(np.isfinite(x[:,order]).all(1))[::-1]
    target=np.flatnonzero(np.isfinite(u[:,order]).all(1))
    if len(good)<K or not len(target):return None
    a=x[good][:,order];b=u[target][:,order]
    dist=np.mean(abs(a[None]-b[:,None]),axis=-1)
    pos=np.argsort(dist,axis=1,kind='stable')[:,:K]
    return target,good[pos],good[:K],np.take_along_axis(dist,pos,axis=1)


def query(z,contract):
    n=len(z['time']);e,v,requested=contract
    assert 0<=e<len(z['entities']) and 0<=v<len(z['consequences'])
    x=z['x'][:,e];data={k:np.full(n,np.nan)for k in KEYS}
    ix=np.full((n,K),-1,np.int32);complete=np.zeros(n,int)
    fields=np.full((n,RANGE),-1,np.int16);base=np.full(n,np.nan)
    num=np.zeros(n,int);nearness=np.full(n,np.nan)
    hit=z['when'][:,e]>0
    for a in range(0,n,UNIT):
        t=z['time'][a]
        hist=unique_past(z,e,t)
        days_=np.arange(a,min(n,a+UNIT));days_=days_[hit[days_]]
        if not len(days_):continue
        if not len(hist):continue
        num[days_]=len(hist);complete[days_]=int(z['due'][hist,e].max())
        if len(hist)<K:continue
        y=z['y'][hist,e,v]
        assert np.isin(y,(0,1)).all()
        if np.ptp(y)==0:continue
        center,now=empirical(x[hist],x[days_])
        terms=np.array(requested,dtype=int)if requested else best_terms(center,y)
        fields[days_]=terms
        out=retrieve(center,now,terms)
        if out is None:continue
        i,chosen,recent,d=out
        row=days_[i]
        ix[row]=hist[chosen]
        assert np.all(z['due'][ix[row],e]<t)
        base[row]=y.mean();nearness[row]=d.mean(1)
        data[MEASURED][row]=y[chosen].mean(1)
        data[LATEST][row]=y[recent].mean()
        data[WRONG][row]=np.roll(y,len(y)//2)[chosen].mean(1)
        data[CURRENT][row]=now[i][:,terms].mean(1)
    valid=ix[:,0]>=0
    for k in KEYS:assert np.array_equal(np.isfinite(data[k]),valid)
    assert not valid[~hit].any()and (complete<z['time']).all()and (ix[valid]>=0).all()
    return data|dict(positions=ix,terms=fields,history=complete,support=num,
          count=valid.astype(int)*K,rate=base,distance=nearness,hit=hit)


def specification(c,h):
    return dict(script=sha(Path(__file__)),producer=sha(file_key(PANEL[c],h)),calendar=c,lag=h,seed=SEED,
         batch=UNIT,neighbors=K,columns=RANGE,base=sha(Path(value_casebooks.__file__)),
         other=sha(Path(value_caseindex.__file__)),repeated_origin='one record per external identifier')


def handle(c,h,j):
    f=ROOT/c/str(h)/(digest(j)+'.json')
    return f,SHELF/c/str(h)/(f.stem+'.npz')


@lru_cache(1500)
def response(c,h,j):
    d=catalog(c,h);f,p=handle(c,h,j)
    spec=specification(c,h);tic=monotonic()
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        r=query(d,j)
        write_file(p,r)
        publish(f,dict(spec=spec,contract=digest(j),file=sha(p),details=metadata_(c,j),
          returned=int(r['hit'].sum()),valid=int((r['count']>0).sum()),seconds=monotonic()-tic,utc=utc()))
    a=read(f)
    assert a['spec']==spec and a['contract']==digest(j)and a['file']==sha(p)
    with np.load(p,allow_pickle=False)as z:res=dict(z)
    assert len(res['hit'])==len(d['time'])
    return res


def flatten(items,exhaustive=True):
    contracts=defaultdict(set)
    for t in TASKS:
        if t not in eligible():continue
        if exhaustive:contracts[calendar(t)].update(machine(t))
    for row in items:
        for d in row['found'].values():contracts[calendar(row['t'])].add(key(d))
    return {k:sorted(v)for k,v in contracts.items()}


def store(dest,items,lag,exhaustive=True):
    begin=monotonic()
    file=dest/('inventory_'+str(lag)+'.json');pool=flatten(items,exhaustive)
    spec=dict(code=sha(Path(__file__)),links=digest(items),archive={c:specification(c,lag)for c in pool},
             contracts=digest(pool),all=exhaustive)
    if not file.exists():
        files={}
        for c in pool:
            for i,j in enumerate(pool[c]):
                response(c,lag,j)
                f,p=handle(c,lag,j)
                files[c+'_'+f.stem]=sha(f)
                if (i+1)%50==0 or i+1==len(pool[c]):
                    print(utc(),c,i+1,len(pool[c]),round(monotonic()-begin,1),flush=True)
        publish(file,dict(spec=spec,files=files,count=len(files),seconds=monotonic()-begin,utc=utc()))
    a=read(file)
    assert a['spec']==spec
    return a


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--delay',type=int,choices=DELAY,default=0)
    a=p.parse_args()
    print(utc(),store(ROUND,links(),a.delay)['count'])
