"""Feedback for typed measurements. Reuse all pre-existing scalar replays byte-for-byte."""
from value_releaseanswers import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
         np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,save_npz,ROOM,REPO,re,offer,responses,
         CATALOG,catalog,values,mark as source,EARLY,TRAIN,PHASES,CLOSE,EXTRA,TURN,
         BINS,TAPE,SERIES,WEEKLY,ISSUED,ASSET,OBSERVED,DERIVATIVE,TAG,enabled,prior,write_file,hour,
         measure,check,header,report,SCALE,FUNDCOL,HORIZON,INTERVAL)
from value_replyprobe import (LOG,quantities,measured,combine,subset_,batches,
     pay,infer,MIN,RIDGE,MAXIMUM,TOL,ENOUGH,UNIT,amounts,possible,moved,STAGES)
from value_replyloss import apply as predict
from value_replyorder import evaluate_actions
from value_replytopic import samples,address,headings
import value_releaseanswers,value_replyprobe,value_replyloss,value_replyorder,value_actionloss

ROOT=ROOM/'replayed'
LOCK=ROOT/'complete.json'
HYBRID='boundary'
MATCH='pair'
COLUMNS=('hit','active','brier','net','shift','sign','numerator','denominator')
JOIN='signed change of open interest versus settlement'
MISSING='extra'
TWO='threshold reached and distance km'


def entry(r):
    if r['kind']==WEEKLY:return 'CFTC '+report.NAMES[r['instrument']]+' weekly'
    if r['kind']==BINS:return 'METAR '+r['instrument']
    if r['kind']==SERIES:return 'SGX Nikkei 225 daily futures'
    if r['kind']==TAPE:return r['instrument']+f' last {INTERVAL} available minute'
    return address(r)


@lru_cache(7)
def missing(t):
    covered={r['instrument']for r in catalog()[t]if r['kind']==BINS}
    return [header('metar_'+a,BINS,a,'METAR and SPECI hourly bins',hour.COLUMNS)
            for r in offer()[t]if r['kind']==ISSUED and (a:=r['instrument']).startswith('K')
            and a not in covered and a[1:]in hour.check()['files']]


def scalar(r,c):
    title=entry(r)
    if r['kind']in (TAPE,ASSET)and c==FUNDCOL[4]:
        c='correlation of log1p minute volume and intra-minute log return'
    return dict(source=r['key'],kind=r['kind'],object=r['instrument'],column=c,request=title+' '+c)


def pairs(t):
    # Request and return both quantities from a single issued record, never a fabricated probability.
    j=0
    for r in offer()[t]:
        if r['kind']==ISSUED:
            for u,scale in enumerate(SCALE):
                key=scalar(r,scale+' inch '+TWO)|dict(kind=HYBRID)
                yield key,(j+3*u,j+3*u+1)
        j+=len(r['columns'])
    for r in catalog()[t]:
        if r['kind']==SERIES:
            yield scalar(r,JOIN)|dict(kind=MATCH),(j,j+1)
        j+=len(r['columns'])


@lru_cache(7)
def inventory(t):
    r=offer()[t]+catalog()[t]+missing(t)
    specs=[scalar(d,c)for d in r for c in d['columns']]
    plan=list(pairs(t))
    if plan:assert max(max(k)for _,k in plan)<len(specs)
    specs+=[d for d,_ in plan]
    assert len(specs)==len(set(v['request']for v in specs))
    return specs


def matrix(t,s,lag=0):
    u=values(t,s,lag);v=responses(t,s,lag)
    for k in ('ids','times','ix'):np.testing.assert_array_equal(u[k],v[k])
    a=[v['x'],u['x']]
    for r in missing(t):
        x,at,idx=measure(r,v['times'],lag)
        check(x,at,idx,v['times'])
        a.append(x)
    return np.column_stack(a),v['x'].shape[1]


@lru_cache(7)
def training(t):
    z=combine(t)
    a,b=matrix(t,EARLY);c,d=matrix(t,TRAIN)
    assert b==d
    ix=np.concatenate([values(t,s)['ix']for s in STAGES])
    rows=np.searchsorted(ix,z['ix'])
    np.testing.assert_array_equal(ix[rows],z['ix'])
    return np.concatenate([a,c])[rows],b


def joint(x,indices):
    y=x[:,indices]
    assert y.shape[1]==2
    return np.where(np.isfinite(y).all(1)[:,None],y,np.nan)


def compare(t,p,y,x,q,now,offset):
    # The previous columns are not fitted again. A scalar and a two-column request have the same cap.
    s,h=infer(p,y,x[:,offset:],q,now[:,offset:])
    specs=[k for _,k in pairs(t)]
    if not specs:return s,h
    a,b=[np.column_stack([joint(v,k)for k in specs])for v in (x,now)]
    w,hit=predict(p,y,a,q,b,np.arange(len(specs)+1)*2)
    return np.concatenate([s,w],axis=1),np.column_stack([h,hit])


def fit(t):
    z=combine(t);p=z['p'].mean(0);x,b=training(t)
    old=quantities(t)
    assert old['hit'].shape[1]==b
    segments=[]
    for use,j in batches(z):
        shift,hit=compare(t,p[use],z['y'][use],x[use],p[j],x[j],b)
        segments.append(dict(index=j,through=np.full(len(j),max(z['end'][use])),shift=shift,hit=hit))
    r={k:np.concatenate([g[k]for g in segments])for k in segments[0]}
    for k in ('index','through'):np.testing.assert_array_equal(old[k],r[k])
    k=r['index']
    assert np.all(r['through']<z['times'][k])and not np.any(r['shift'][~r['hit']])
    g=pay(subset_(z,k),r['shift'])
    out={k:v for k,v in old.items()if k not in COLUMNS}
    for key in COLUMNS:
        out[key]=np.concatenate([old[key],(r if key in r else g)[key]],axis=1)
    assert len(inventory(t))==out['hit'].shape[1]
    return out


def feedback(z,r):
    past=samples(r,0);after=samples(r,1)
    z1=subset_(z,after['index'])
    np.testing.assert_array_equal(after['ids'],z1['ids'])
    assert max(z['end'][past['index']])<min(z1['times'])
    scale=amounts(past)
    return z1,after,scale,evaluate_actions(z1,after,scale)


def audit(t,r):
    z=combine(t);a=samples(r,0)
    _,b,w,d=feedback(z,r)
    for j,meta in enumerate(inventory(t)):
        fields=dict(t=t,j=j,**meta,earlier=int(a['hit'][:,j].sum()),profit=float(a['brier'][:,j].sum()),
            net=float(a['net'][:,j].sum()),negative=w[j,0],positive=w[j,1],n=len(b['ids']))
        for k,v in d.items():fields[k]=float(v[:,j].sum())
        yield fields


def config():
    return dict(seed=SEED,seeds=list(SEEDS),clock=sha(CATALOG),archive=[sha(source(s,0))for s in STAGES],
          base=sha(LOG),code=sha(Path(__file__)),cap=MAXIMUM,minimum=MIN,ridge=RIDGE,batch=UNIT,
          scripts=[sha(Path(m.__file__))for m in (value_releaseanswers,value_replyprobe,value_replyloss,
                    value_replyorder,value_actionloss)])


def run():
    tic=monotonic();cfg=config()
    if LOCK.exists():validated();return
    rows=[];files={}
    for t in TASKS:
        if not enabled(t):continue
        p=ROOT/(t+'.json');f=p.with_suffix('.npz')
        if not p.exists():
            d=fit(t)
            write_file(f,d)
            publish(p,dict(spec=cfg,file=sha(f),catalog=digest(inventory(t)),rows=list(audit(t,d))))
        m=read(p)
        assert m['spec']==cfg and m['file']==sha(f)and m['catalog']==digest(inventory(t))
        rows+=m['rows'];files[t]=sha(p)
        print(utc(),t,len(m['rows']),round(monotonic()-tic,1),flush=True)
    publish(LOCK,dict(spec=cfg,summary=table(LOCK.with_suffix('.csv'),rows),files=files,utc=utc(),
                   seconds=monotonic()-tic))


@lru_cache(1)
def validated():
    d=read(LOCK)
    assert d['spec']==config()and d['summary']==sha(LOCK.with_suffix('.csv'))
    return d


@lru_cache(7)
def rewards(t):
    p=ROOT/(t+'.json');f=p.with_suffix('.npz')
    assert validated()['files'][t]==sha(p)
    d=read(p)
    assert d['file']==sha(f)and d['catalog']==digest(inventory(t))
    with np.load(f,allow_pickle=False)as z:return dict(z)


def current(t,s,lag=0):
    a,h=measured(t,s,lag)
    if not enabled(t):return a,h
    x,b=training(t);now,m=matrix(t,s,lag)
    assert b==m
    z=combine(t);r=prior(t,s)
    assert max(z['end'])<min(r['times'])
    c,d=compare(t,z['p'].mean(0),z['y'],x,r['p'].mean(0),now,m)
    assert a.shape[1]+c.shape[1]==len(inventory(t))
    return np.concatenate([a,c],axis=1),np.column_stack([h,d])


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
