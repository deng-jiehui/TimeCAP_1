"""Estimate each answer's conditional effect and standalone probability using only settled histories."""
from value_compendium import (BASE,INDEX,GENERATORS,METHODS,SCHEMAS,instrument,dictionary,material,OUT,
       Path,TASKS,SPEC,SEED,SEEDS,read,sha,digest,utc,monotonic,publish,table,Counter,np,ArgumentParser,
       lru_cache,defaultdict,data,SETUP,MIN,EPS,store)
from value_last import (prior,batch,before,source_free,limit,posterior,condition,receipt)
from value_data import (DAY,training,stats,vote)
from value_critique import ROLES
from value_panel import marker
from scipy.special import ndtri,softmax
from scipy.stats import rankdata
import value_compendium,value_last

TARGET=BASE/'read'
DEVELOP=('cal','review')
RIDGE=8.
CAP=2.
READERS=('residual','direction','standalone')
TOL=1.e-8


@lru_cache(28)
def state(t,s):
    if s=='early':
        z=prior(batch(t,'fit'),1.5)
        j=before(t,'fit')
        return {k:(v[:,:j]if k in ('p','pred','off','slope')else v[:j])for k,v in z.items()
            if k in ('p','pred','off','slope','ix','ids','times','start','end','dates')}
    return source_free(t,s)


def previous(s):return ('early',)+ROLES[:ROLES.index(s)]


def controls(z):
    p=z['p'].mean(0)
    w=2*np.pi*z['times']/DAY/365.2425
    return np.column_stack([np.ones(len(w)),p,p**2,np.sin(w),np.cos(w),
                           (z['start']-z['times'])/DAY,(z['end']-z['start'])/DAY])


def history(t,s):
    cut=limit(t,s)
    info=defaultdict(list)
    z=state(t,s)
    for earlier in previous(s):
        a=state(t,earlier)
        good=a['end']<cut
        for k in ['ids','ix','times','end']:info[k].append(a[k][good])
        info['context'].append(controls(a)[good])
        info['p'].append(a['p'][:,good].mean(0))
    x={k:np.concatenate(v)for k,v in info.items()}
    assert x['end'].max()<cut and cut==z['times'].min()
    assert not set(z['ids'])&set(x['ids']) and np.all(np.diff(x['ix'])>0)
    assert np.all(np.diff(x['times'])>=0)
    x['y']=training(t)[x['ix']]
    return x,z


def normal(x,u):
    # Ranks, location and scale always refer to the earlier releases, even for unseen values.
    n,m=x.shape
    out=np.zeros((n+len(u),m));ok=np.zeros_like(out,bool)
    all_=np.concatenate([x,u])
    for j in range(m):
        prior=x[np.isfinite(x[:,j]),j]
        if len(prior)<MIN or np.ptp(prior)<EPS:continue
        a=np.sort(prior);v=all_[:,j];valid=np.isfinite(v)
        y=v[valid]
        rank=a.searchsorted(y,side='left')+a.searchsorted(y,side='right')
        out[valid,j]=ndtri((.5*rank+.5)/(len(prior)+1.))
        ok[:,j]=valid
    return out,ok


def residual(c,new,z,valid):
    # Column-specific availability. A missing measurement cannot act as a class indicator.
    n=len(c);d=c.shape[1]
    mask=valid[:n].astype(float)
    xx=(mask.T@((c[:,:,None]*c[:,None,:]).reshape(n,-1))).reshape(-1,d,d)
    xy=(z[:n]*mask).T@c
    beta=np.linalg.solve(xx+1.e-3*np.eye(d),xy[...,None])[...,0]
    expected=np.vstack([c,new])@beta.T
    return np.where(valid,(z-expected).clip(-3.,3.),0.)


def fit_step(p,x,y):
    # One regularized Fisher update per proposed scalar contrast. Treat seeds as a single exposure.
    k=p.shape[1]
    grad=x.T@(np.eye(k)[y]-p)
    matrix=np.eye(k)[None]*p[:,None,:]-p[:,:,None]*p[:,None,:]
    hess=((x*x).T@matrix.reshape(len(x),-1)).reshape(-1,k,k)
    coef=np.linalg.solve(hess+RIDGE*np.eye(k),grad[...,None])[...,0]
    np.testing.assert_allclose(coef.sum(-1),0.,atol=TOL)
    return coef


def shift(x,coef):
    delta=x[:,:,None]*coef[None]
    return delta/np.maximum(1.,np.max(abs(delta),axis=-1,keepdims=True)/CAP)


def direct(x,u,y,k,present):
    # Common-variance normal model for the empirical rank; shrink means toward no association.
    one=np.eye(k)[y]
    n=len(y)
    count=present[:n].T.astype(float)@one
    freq=(count+1.)/(count.sum(1,keepdims=True)+k)
    loc=(x.T@one)/(count+RIDGE)
    within=(np.sum(x*x,axis=0)-(loc**2*count).sum(1))/(count.sum(1)+1.)
    var=np.maximum(.1,within)
    ll=(u[:,:,None]-.5*loc)*loc/var[None,:,None]+np.log(freq)
    return softmax(ll,-1)


def estimate(h,z,bank):
    x=bank['values']
    old=h['ix'];now=z['ix']
    n=len(old)
    v,good=normal(x[old],x[now])
    r=residual(h['context'],controls(z),v,good)
    match=good[n:]&(len(np.unique(h['y']))>=2)
    answer=dict(ids=z['ids'],ix=now,observed=match,
                supported=((good[:n].sum(0)>=MIN)&(len(np.unique(h['y']))>=2)),
                hits=bank['receipts'][now]!='',stamp=bank['published'][now])
    assert np.all(answer['stamp']<z['times'][:,None])
    assert not np.any(match&~answer['hits'][:,bank['source']])
    for name,features in [('residual',r),('direction',v)]:
        beta=fit_step(h['p'],features[:n],h['y'])
        answer[name]=np.where(match[:,:,None],shift(features[n:],beta),0.)
    baseline=direct(v[:n],v[n:],h['y'],h['p'].shape[-1],good)
    answer['standalone']=np.where(match[:,:,None],baseline,z['p'].mean(0)[:,None])
    answer['expected']=r[n:]-v[n:]
    answer['numbers']=v[n:]
    answer['coefficient']=fit_step(h['p'],r[:n],h['y'])
    return answer


def mark(t,s):return TARGET/s/(t+'.json')


def setup(t,s):
    return dict(task=t,stage=s,program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
        dictionary=sha(instrument(t)),inputs=sha(INDEX),parameters=[RIDGE,CAP,MIN],
        software=[sha(Path(m.__file__))for m in (value_compendium,value_last)],
        parent=[sha(receipt(v))for v in ROLES[:ROLES.index(s)+1]])


def make(t,s):
    dest=mark(t,s);p=dest.with_suffix('.npz')
    tic=monotonic()
    cfg=setup(t,s)
    if not dest.exists():
        assert not (OUT/'frozen.json').exists()
        h,z=history(t,s)
        bank=material(t)
        ans=estimate(h,z,bank)
        info=dict(t=t,s=s,prefix=len(h['ids']),n=len(z['ix']),supported=int(ans['supported'].sum()),
            last=int(max(h['end'])),first=int(min(z['times'])))
        publish(dest,dict(spec=cfg,info=info,hash=store(p,ans),utc=utc(),seconds=monotonic()-tic))
    r=read(dest)
    assert cfg==r['spec']and sha(p)==r['hash']
    print(utc(),r['info'],round(monotonic()-tic,1))


@lru_cache(21)
def reading(t,s):
    dest=mark(t,s);p=dest.with_suffix('.npz')
    r=read(dest)
    assert r['spec']==setup(t,s) and sha(p)==r['hash'] and r['info']['last']<r['info']['first']
    with np.load(p,allow_pickle=False)as fp:v=dict(fp)
    z=state(t,s)
    np.testing.assert_array_equal(z['ids'],v['ids'])
    np.testing.assert_array_equal(z['ix'],v['ix'])
    return z,material(t),v


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',nargs='+',choices=ROLES)
    a=p.parse_args()
    dictionary()
    for s in a.stage:
        for t in TASKS:make(t,s)
