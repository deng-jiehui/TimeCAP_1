"""Extract pre-query similarities once. Outcomes are reconstructed per predictor only on past replay dates."""
from value_actioncredit import (DESK,MARKET,STAGES,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,
        TRAIN,CLOSE,utc,np,ArgumentParser,Counter,monotonic,lru_cache,prior,check,catalog,cases,ANON,
        FULL,MODES,bank,finished,mark,STORE,SPLIT,GAIN,FIX,PERMUTE,readback,observed,group,features,table)
from value_actionmarket import elapsed,ingredient,amounts
from value_replyprobe import moved,TOL
from value_replymatch import write_file
from value_actionplan import ORDER
import value_actioncredit,value_actionmarket,value_actionencode

HOME=DESK/'separation'
BASE=HOME/'index.json'
SEQUENCE=('common','contrast')
SIGNALS=('gain','fix')
NU=1.e-12


def identity():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),order=sha(ORDER),prices=sha(MARKET),
        replay=sha(SPLIT),data=[sha(mark(k))for k in MODES],projections=list(SEQUENCE),
        objective=list(SIGNALS),procedures=[sha(Path(p.__file__))for p in
             (value_actioncredit,value_actionmarket,value_actionencode)])


def gram(p,axis):
    # Combine evidence from the two assignments of labels. The final residuals are not logit scores.
    z=p.reshape(len(p)//2,2,-1)
    x=z[:,0]+axis*z[:,1]
    u=x/np.maximum(NU,np.linalg.norm(x,axis=1,keepdims=True))
    return u@u.T


def matrix(mode):
    features=bank(mode)
    p=np.concatenate([features[s]['u'].float().numpy()for s in STAGES],axis=0)
    assert len(p)==2*sum(len(catalog(s))for s in STAGES)and np.isfinite(p).all()
    return {k:gram(p,a)for k,a in zip(SEQUENCE,(1.,-1.),strict=True)}


def temporal(t):
    z,d=elapsed(t);w=amounts(ingredient(t,0))
    p=z['p'][:,:,None,:]
    active=(np.max(abs(d['shift']),axis=-1)>TOL)
    a=np.where(d['sign']>0.,w[:,1],np.where(d['sign']<0.,w[:,0],0.))
    q=np.where((active&(a>0))[None,:,:,None],p+a[None,:,:,None]*(moved(p,d['shift'][None])-p),p)
    new=(z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q).argmax(-1)
    old=z['pred'][:,:,None]
    onehot=np.eye(p.shape[-1])[z['y']][None,:,None,:]
    gain=.5*(((onehot-p)**2-(onehot-q)**2).sum(-1))
    net=(new==z['y'][None,:,None])*1.-(old==z['y'][None,:,None])
    return z,gain,net


def targets():
    rows=catalog(TRAIN);older=observed()
    y=np.full((len(rows),len(SEEDS),2),np.nan)
    for t in TASKS:
        keys=[(idx,r)for idx,r in enumerate(rows)if r['t']==t]
        if not keys:continue
        z,g,n=temporal(t)
        for label,r in keys:
            i=r['i'];j=r['j']
            assert z['ids'][i]==r['id']and z['end'][i]==older[label]['deadline']
            y[label,:,0]=g[:,i,j];y[label,:,1]=n[:,i,j]
    np.testing.assert_allclose(y.mean(1),[[r['gain'],r['net']]for r in older],atol=1.e-10,rtol=1.e-8)
    return dict(y=y,end=np.array([r['deadline']for r in older]))


def describe(z):
    rows=catalog(TRAIN)
    for t in (*TASKS,'active'):
        by=group([r for r in rows if t=='active'or r['t']==t])
        if not by:continue
        y=z['y'][[i for i,r in enumerate(rows)if t=='active'or r['t']==t]].mean(1)
        for j,name in enumerate(SIGNALS):
            u=[y[h,j]for h in by]
            within=np.mean([b.var()for b in u]);total=np.mean([(b*b).mean()for b in u])
            yield dict(task=t,k=name,decisions=len(by),multiple=sum(len(g)>1 for g in by),
                distinct=sum(np.ptp(b)>NU for b in u),positive=sum(b.max()>0. for b in u),
                negative=sum(b.min()<0. for b in u),both=sum((b.min()<0.)and(b.max()>0.)for b in u),
                within=float(within),total=float(total),ratio=float(within/max(total,NU)))


def path(mode):return HOME/(mode+'.npz')


def save(mode,fn,config):
    dest=path(mode);tag=dest.with_suffix('.json')
    if not tag.exists():
        d=fn()
        if dest.exists():
            with np.load(dest,allow_pickle=False)as old:
                for k,v in d.items():np.testing.assert_array_equal(old[k],v)
        else:write_file(dest,d)
        publish(tag,dict(spec=config,file=sha(dest)))
    assert read(tag)==dict(spec=config,file=sha(dest))
    return sha(tag)


def run():
    if BASE.exists():verify();return
    tic=monotonic();cfg=identity();check();readback()
    files={'rewards':save('rewards',targets,cfg)}
    with np.load(path('rewards'),allow_pickle=False)as z:rows=list(describe(dict(z)))
    for m in MODES:
        files[m]=save(m,lambda:matrix(m),cfg)
        print(utc(),m,round(monotonic()-tic,1),flush=True)
    publish(BASE,dict(spec=cfg,files=files,summary=table(BASE.with_suffix('.csv'),rows),
              utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def verify():
    d=read(BASE)
    assert d['spec']==identity()and d['summary']==sha(BASE.with_suffix('.csv'))
    for m,h in d['files'].items():
        dest=path(m);tag=dest.with_suffix('.json')
        assert sha(tag)==h and read(tag)==dict(spec=d['spec'],file=sha(dest))


@lru_cache(3)
def arrays(mode):
    verify()
    assert mode in (*MODES,'rewards')
    with np.load(path(mode),allow_pickle=False)as d:return dict(d)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
