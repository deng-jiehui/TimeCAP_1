"""Predict incremental, signed likelihoods at a fixed forecast without a recalibration intercept.

A learned index is a single timestamped view plus a requested quantity. Projection can use the
forecast and the calendar; observed values are withheld until the matching row is acquired.
"""
from value_transit import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,load as catalogue,query)
from scipy.special import ndtri
from scipy.stats import rankdata
from value_spine import load as support,stamp as support_mark
import value_transit,value_spine

BOOK=ROOT/'sensitivities'
STYLES=('adjusted','joint','raw','stable','continuous')
BASIC=STYLES[0]
RIDGE=4.
NORM=2.5
CONTEXT=1.
DURATION=8


def basis(t):
    rows=catalogue(t)
    x=np.column_stack([row['x']for row in rows])
    options=[]
    for j,row in enumerate(rows):
        for i,key in enumerate(row['keys']):
            options.append(dict(receipt=j,k=i,name=key,text=row['fields'][i],group=row['group'],code=row['code'],
                   title=row['title'],axis=row['axis'],repeat=row['related'],origin=row['origin'],cost=row['cost']))
    assert len(options)==x.shape[1]
    return x,options


def normal(v,ix):
    n=len(ix);prior=v[ix];ok=np.isfinite(prior)
    seen=ok.sum(0)
    obs=np.isfinite(v)&(seen>=MIN)
    x=np.zeros_like(v,dtype=float)
    for j in np.flatnonzero(seen>=MIN):
        base=np.sort(prior[ok[:,j],j])
        if np.ptp(base)<EPS:
            obs[:,j]=False
            continue
        y=v[obs[:,j],j]
        rank=base.searchsorted(y,side='left')+base.searchsorted(y,side='right')
        x[obs[:,j],j]=ndtri((rank+1.)/(2.*(len(base)+1.))).clip(-NORM,NORM)
    assert np.isfinite(x).all()
    return x,obs


def centered(c,test,x,obs):
    n=len(c);d=c.shape[1]
    mask=obs[:n].astype(float)
    gram=(mask.T@((c[:,:,None]*c[:,None,:]).reshape(n,-1))).reshape(-1,d,d)
    xy=(x[:n]*mask).T@c
    penalty=np.diag([EPS]+[CONTEXT]*(d-1))
    beta=np.linalg.solve(gram+penalty,xy[...,None])[...,0]
    pred=np.vstack([c,test])@beta.T
    return np.where(obs,(x-pred).clip(-NORM,NORM),0.)


def score(p,y,x):
    # Regularized one-step multinomial score update for each query under the recorded prior.
    k=p.shape[-1]
    eye=np.eye(k)
    variance=eye[None]*p[:,None,:]-p[:,:,None]*p[:,None,:]
    jac=((x*x).T@variance.reshape(len(x),-1)).reshape(-1,k,k)
    residual=eye[y]-p
    cov=x.T@residual
    partial=np.stack([x[i].T@residual[i]for i in np.array_split(np.arange(len(x)),2)])
    beta=np.linalg.solve(jac+RIDGE*eye,cov[...,None])[...,0]
    np.testing.assert_allclose(np.sum(beta,-1),0.,atol=1.e-7)
    # Estimated improvement on each half under a common linearized effect. This is fit evidence only.
    credit=(partial*beta[None]).sum(-1)
    return beta,credit


def continuous(t,s,h,x):
    src=support(t,s)
    i=h['ix'];k=h['p'].shape[1]
    target=src['actual'][i]
    assert np.all((target[:,None]>src['cuts'][i]).sum(1)==h['y'])
    # A bounded estimate of within-class severity. Never change a label for a rare observation.
    r=(target-np.median(target))/max(.1,np.std(target))
    r=r.clip(-NORM,NORM)
    design=np.column_stack((r,abs(r)))
    c=h['context']
    nuisance=np.linalg.solve(c.T@c+np.eye(c.shape[1]),c.T@design)
    residual=design-c@nuisance
    slopes=x.T@residual/((x*x).sum(0)[:,None]+RIDGE)
    totals=np.eye(k)[h['y']].T
    means=(totals@design)/totals.sum(-1,keepdims=True).clip(min=1)
    means-=means.mean(0,keepdims=True)
    precision=np.linalg.inv(residual.T@residual/len(r)+.25*np.eye(2))
    return slopes@precision@means.T


def previous_indices(h,z):
    times=np.r_[h['times'],z['times']]
    ix=np.r_[h['ix'],z['ix']]
    pos=times.searchsorted(z['times'],side='left')-1
    assert np.min(pos)>=0 and np.all(times[pos]<z['times'])
    return ix[pos]


def compute(t,s):
    h,z=history(t,s)
    v,options=basis(t)
    n=len(h['ix']);ix=np.r_[h['ix'],z['ix'],previous_indices(h,z)]
    sample=v[ix]
    x,ok=normal(sample,np.arange(n));c=h['context'];test=controls(z)
    dup=np.tile(test,(2,1))
    d=centered(c,dup,x,ok)
    simple=centered(c[:,:1],dup[:,:1],x,ok)
    beta,credit=score(h['p'],h['y'],d[:n])
    raw,_=score(h['p'],h['y'],simple[:n])
    # General mixing reads only one field. An additional control reads all the fields from the same receipt.
    target=continuous(t,s,h,d[:n])
    stable=np.all(credit>EPS,axis=0)
    keep=np.isfinite(sample[n:])
    shape=(len(z['ix']),len(options))
    meta=dict(options=options,task=t,past=n,last=int(max(h['end'])),cut=int(min(z['times'])),
         history=digest(h['ids'].tolist()))
    return dict(ids=z['ids'],ix=z['ix'],prior=ix[-len(z['ix']):],beta=beta,raw=raw,continuous=target,
          stable=stable,gross=credit,adjusted=d[n:].reshape((2,)+shape),plain=simple[n:].reshape((2,)+shape),
          available=keep.reshape((2,)+shape),support=ok[:n].sum(0),active=ok[n:].reshape((2,)+shape)),meta


def mark(s):return BOOK/s/'complete.json'


def config(s):
    from value_last import receipt
    return dict(code=sha(Path(__file__)),inventory=sha(DONE),support=sha(support_mark(s)),stage=s,
          stages=[sha(receipt(q))for q in STAGES[:STAGES.index(s)+1]],methods=list(STYLES),min=MIN,
          max=NORM,context=CONTEXT,bound=BOUND,ridge=RIDGE,seed=SEED,seeds=list(SEEDS),
          parents=[sha(Path(m.__file__))for m in (value_transit,value_spine)])


def build(s):
    f=mark(s);params=config(s);tic=monotonic()
    if f.exists():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').is_file()
    files={}
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        if not q.exists():
            start=monotonic();d,r=compute(t,s)
            if not p.exists():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in d.items():np.testing.assert_array_equal(src[k],v)
            publish(q,dict(cfg=params,file=sha(p),info=r,utc=utc(),seconds=monotonic()-start))
        a=read(q)
        assert a['cfg']==params and a['file']==sha(p)
        files[t]=sha(q)
    publish(f,dict(cfg=params,files=files,utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,round(monotonic()-tic,2))


@lru_cache(24)
def load(t,s):
    f=mark(s);q=f.parent/(t+'.json');p=q.with_suffix('.npz');r=read(f);m=read(q)
    assert r['cfg']==m['cfg']==config(s)and sha(p)==m['file']and sha(q)==r['files'][t]
    z=state(t,s)
    assert m['info']['last']<m['info']['cut']==min(z['times'])
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    for k in ('ix','ids'):np.testing.assert_array_equal(d[k],z[k])
    return z,dict(**d,options=m['info']['options'])


def bounded(d):
    size=np.ptp(d,axis=-1)
    return d*np.minimum(1.,BOUND/np.maximum(size,EPS))[...,None]


def changes(d,style=BASIC,old=0):
    x=d['plain'if style=='raw'else 'adjusted'][old]
    beta=d[style]if style in ('raw','continuous')else d['beta']
    if style=='stable':beta=beta*d['stable'][:,None]
    v=x[...,None]*beta
    if style=='joint':
        group=np.array([o['receipt']for o in d['options']])
        ends=np.r_[0,np.flatnonzero(group[1:]!=group[:-1])+1]
        total=np.add.reduceat(v,ends,axis=1)
        count=np.add.reduceat((d['active'][old]&(np.ptp(beta,axis=1)>EPS)).astype(float),ends,axis=1)
        seen=np.logical_or.reduceat(d['available'][old],ends,axis=1)
        delta=total/np.sqrt(np.maximum(1.,count))[...,None]
        return bounded(delta[:,group]),seen[:,group]
    assert not np.any(v[~d['available'][old]])
    return bounded(v),d['available'][old]


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES,nargs='+')
    for s in p.parse_args().stage:build(s)
