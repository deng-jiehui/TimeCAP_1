"""Historical placebo draws. Keep the actual requests and the current state, exchange only the dated body."""
from value_isolate import (TRIAL as CONTROL,BASE,SEED,SEEDS,TASKS,OUT,Path,np,sha,read,publish,table,monotonic,
        utc,lru_cache,ArgumentParser,mark,result,pick,load,profile,link,shown,logistic,condition,adjust,
        settled,residuals,delta,TOL,CAP,training,DAY,record_ids)
from value_data import stats
from value_pairs import BLOCKS
from value_transfer import articles
from value_predicates import latest,expanded
import value_isolate,value_transfer

DRAW=1999
CHUNK=64
DEST=BASE/'placebo'
READINGS=('macro_f1','accuracy','brier','kappa','balanced_accuracy')
EPS=1.e-10


def blocks(rng,n,available,width,count):
    assert available>0 and min(n,width,count)>0
    u=rng.random((count,(n+width-1)//width))
    # Contiguous earlier issues, sampled with replacement and circular edges.
    return (np.floor(u*available).astype(int).repeat(width,axis=1)[:,:n]+(np.arange(n)%width))%available


def metrics(y,a,q):
    # Row order is draw, training seed and time. Always weight seeds equally.
    k=q.shape[-1]
    n=len(y)
    assert a.shape==q.shape[:-1]and n==a.shape[-1]
    m=a.reshape(-1,n)
    codes=(y*k+m)+np.arange(len(m))[:,None]*k*k
    cm=np.bincount(codes.ravel(),minlength=len(m)*k*k).reshape(*a.shape[:-1],k,k)
    diag=cm.diagonal(axis1=-2,axis2=-1)
    pred=cm.sum(-2);actual=cm.sum(-1)
    f1=(2*diag/(actual+pred).clip(min=1)).mean(-1)
    accuracy=diag.sum(-1)/n
    chance=(actual*pred).sum(-1)/(n*n)
    kappa=(accuracy-chance)/np.maximum(EPS,1.-chance)
    ba=(diag/actual.clip(min=1)).mean(-1)
    brier=.5*((q-np.eye(k)[y])**2).sum(-1).mean(-1)
    return np.stack([f1,accuracy,brier,kappa,ba],axis=-1).mean(1)


def measured(y,arm):
    return metrics(y,arm['pred'][None],arm['p'][None])[0]


def series(t):
    # Descriptive development only. No access to any final-period outcomes.
    s='cal'
    frozen=result(CONTROL,t,s)
    agent=pick(frozen,'agent')
    base=pick(frozen,'routine')
    y=training(t)[frozen['ix']]
    reference=measured(y,agent)
    np.testing.assert_allclose(reference[0],stats(y,agent['pred'],agent['p'])[:,0].mean(),atol=EPS)
    live=np.flatnonzero((agent['step']>0).any(0))
    if not len(live):return reference,None
    z,b,d=load(t,s)
    idx=b['access'][live,agent['request'][0,live]]
    assert np.all(idx>=0)
    keys=set(zip(d['family'][idx],d['issuer'][idx]))
    assert len(keys)==1
    g,issuer=next(iter(keys))
    h=settled(t,s,int(z['times'].min()))
    assert h['end']<min(z['times'])
    hist=h['entries'][g]
    cols=sorted({key for i,fields in hist for key in fields})
    x=adjust(z)[live]
    all_=shown(z,d)
    fields=[all_[j]for j in idx]
    fit=profile(h,g,cols,x,fields)
    scale=np.sqrt(np.average((fit['x']**2).sum(-1),weights=fit['w']))
    assert scale>TOL
    coef=logistic(fit['x']/scale,fit['p'],fit['y'],fit['w'])/scale
    current,mask,expected,other,valid=residuals(h,g,cols,x,fields)
    test=delta(current,mask,expected,coef)
    np.testing.assert_allclose(test,d['domestic'][idx],atol=1.e-8)
    # Keep one observation from the exact same issuer per earlier origin.
    accepted=[]
    db=expanded()
    for j,(i,item)in enumerate(hist):
        keep=[r for name,u,hsh,r in latest(db,h['ids'][i])if name==(g,issuer)]
        if keep and keep[0]==item:accepted.append(j)
    assert len(accepted)>0
    active=np.asarray(accepted)
    when=np.array([hist[j][0]for j in active])
    assert np.all(np.diff(when)>0)and h['times'][when[-1]]<min(z['times'])
    # Remove all of the current data and measurement masks. Only the query schedule and original size remain.
    return reference,dict(y=y,n=len(y),live=live,z=z,step=agent['step'],p=base['p'],
            pred=base['pred'],past=other[active],visible=valid[active],expected=expected,
            coef=coef,issuer=issuer,inputs=len(active),group=g)


def simulate(data,sample):
    p=data['p'];z=data['z'];live=data['live']
    n=len(sample);idx=sample[:,live]
    b=data['past'][idx];mask=data['visible'][idx]
    change=delta(b,mask,data['expected'],data['coef'])
    q=np.broadcast_to(p,(n,*p.shape)).copy()
    q[:,:,live,:]=condition(q[:,:,live,:],change[:,None],data['step'][:,live])
    a=(z['off']+z['slope']*q).argmax(-1)
    return metrics(data['y'],a,q)


def summarize(t,width,actual,sim):
    rows=[]
    for j,k in enumerate(READINGS):
        a=actual[j];v=sim[:,j]
        favorable=v<=a if k=='brier'else v>=a
        rows.append(dict(task=t,width=width,metric=k,actual=float(a),reference=float(v.mean()),
            difference=float(a-v.mean()),low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)),
            matches_or_better=int(favorable.sum()),rate=float(favorable.mean()),draws=len(v)))
    return rows


def run():
    start=monotonic()
    f=DEST/'completion.json'
    cfg=dict(stage='cal',source=sha(mark(CONTROL,'cal')),code=sha(Path(__file__)),
            signed=[sha(Path(m.__file__))for m in (value_isolate,value_transfer)],seed=SEED,
            seeds=list(SEEDS),draws=DRAW,widths=list(BLOCKS),unit='successive earlier issues per subject')
    if f.exists():
        assert read(f)['cfg']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    totals={k:np.zeros((DRAW,len(READINGS)))for k in BLOCKS};actuals=[];reports=[];subjects={}
    for t in TASKS:
        actual,data=series(t)
        actuals.append(actual)
        if data is None:
            for width in BLOCKS:totals[width]+=actual
            continue
        subjects[t]={k:data[k] for k in ('issuer','inputs','group','n')}
        for width in BLOCKS:
            # Same unit-interval start draws for tasks sharing a clock and forecast count.
            rng=np.random.default_rng([SEED,width,data['n']])
            sample=blocks(rng,data['n'],data['inputs'],width,DRAW)
            sim=np.vstack([simulate(data,sample[i:i+CHUNK])for i in range(0,DRAW,CHUNK)])
            totals[width]+=sim
            reports+=summarize(t,width,actual,sim)
        print(utc(),t,subjects[t],round(monotonic()-start,1))
    for width in BLOCKS:
        result_=summarize('equal7',width,np.mean(actuals,axis=0),totals[width]/len(TASKS))
        reports+=result_
        print(utc(),result_[0])
    publish(f,dict(cfg=cfg,subjects=subjects,output=table(DEST/'metrics.csv',reports),
            utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':run()
