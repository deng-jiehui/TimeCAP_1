"""Distribute evidence over the outcomes of the reported interval, then marginalize the unobserved part.

For each earlier event type C learn a channel T[y,c]. If d is a likelihood correction for C,
the correction for Y is log(sum_c T[y,c] exp(d[c])). A short negative cannot erase residual risk.
"""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_casebook import resolve,metadata
from value_immediate import score,basis,normal,centered,previous_indices,support,support_mark
from scipy.special import logsumexp
from value_proceeds import outcomes,KEYS
import value_immediate,value_casebook,re

HOME=ROOT/'intervals'
MODES=('subset','typed','severity','combined')
PRIOR='subset'
AA=1.e-9


def window(axis):
    m=re.fullmatch(r'forecast hours (\d+) to (\d+) after decision',axis)
    if m:
        i,j=map(int,m.groups());assert 0<=i<j<=24
        return i,j
    return 0,0


def channel(y,x,k,l):
    assert len(x)==len(y)and len(x)>0
    mat=np.eye(k)[y].T@np.eye(l)[x]
    absent=mat.sum(1)==0
    if absent.any():mat[absent]=mat.sum(0)
    return mat/mat.sum(1,keepdims=True)


def transfer(t,d):
    # Stable computation, including literal zeros for structurally impossible combinations.
    assert t.ndim==2 and d.shape[-1]==t.shape[-1]
    np.testing.assert_allclose(t.sum(1),1.)
    assert np.min(t)>=0. and np.isfinite(d).all()
    a=d.max(-1,keepdims=True)
    q=np.exp(d-a)@t.T
    output=np.log(np.maximum(q,np.finfo(float).tiny))+a
    output-=output.mean(-1,keepdims=True)
    return np.where((np.ptp(d,axis=-1)<=AA)[...,None],0.,output)


def subtarget(series,extra,y,ix,span,mode,continuous,k):
    depth=series.shape[-1]
    lo,hi=span if span!=(0,0)else (0,depth)
    assert 0<=lo<hi<=depth and np.array_equal(series.max(1),y)
    portion=series[:,lo:hi]
    sub=portion.max(1).astype(int)
    if mode=='subset' or depth==1 and mode=='typed':return sub,k
    if mode=='typed':
        # If simultaneous subtypes occur the exact benchmark-positive takes precedence.
        # The auxiliary categories only split the negative part of this interval.
        labels=sub.copy()
        for j,key in enumerate(('light','frozen')):
            if key not in extra:continue
            occurs=extra[key][ix,lo:hi].any(1)
            labels[(sub==0)&occurs]=k+j
        return labels,k+2
    if mode=='severity':
        v=portion.mean(1)if depth>1 else continuous
        category=sub.copy()
        for c in range(k):
            r=sub==c
            if r.any():category[r]+=k*(v[r]>np.median(v[r])).astype(int)
        return category,2*k
    raise ValueError(mode)


def features(t,s,h,z):
    x,options=basis(t)
    ix=np.r_[h['ix'],z['ix'],previous_indices(h,z)]
    sample=x[ix]
    values,valid=normal(sample,np.arange(len(h['ix'])))
    d=centered(h['context'],np.tile(controls(z),(2,1)),values,valid)
    return d,valid,options


def summary(t,s):
    h,z=history(t,s);p=h['p'];n,k=p.shape
    r=resolve(t,s);ix=h['ix'];y=h['y']
    np.testing.assert_array_equal(r['target'][ix],y)
    np.testing.assert_array_equal(r['ids'][ix],h['ids'])
    assert r['ends'][ix].max()<z['times'].min()
    q=r['components'][ix]
    value=support(t,s)['actual'][ix]
    d,visible,options=features(t,s,h,z)
    length=len(z['ix']);m=len(options);shape=(2,length,m,k)
    out=np.zeros((len(MODES),*shape),np.float32)
    valid=np.zeros((2,length,m),bool)
    saved=[]
    past=data(t)
    aligned=past['times']==past['start']
    scopes=defaultdict(list)
    for j,o in enumerate(options):scopes[window(o['axis'])].append(j)
    for span,cols in scopes.items():
        # A predecessor period is not a subperiod. Current aligned windows can be queried;
        # the stale comparison is deliberately substituted as if it was current.
        ids=np.array(cols)
        use=np.ones(len(ix),bool)if span==(0,0)else aligned[ix]
        inc=np.ones(length,bool)if span==(0,0)else aligned[z['ix']]
        valid[:,:,ids]=visible[n:,ids].reshape(2,length,len(ids))&inc[None,:,None]
        x=d[:n,ids]
        value_=d[n:,ids]
        for mode in MODES[:-1]:
            comp,l=subtarget(q,r,y,ix,span,mode,value,k)
            cond=channel(y[use],comp[use],k,l)
            prior=p@cond
            beta,g=score(prior[use],comp[use],x[use])
            dsub=bounded(value_[...,None]*beta)
            disp=transfer(cond,dsub).reshape(2,length,len(ids),k)
            dest=out[MODES.index(mode)]
            dest[:,:,ids]=np.where(valid[:,:,ids,None],disp,0.)
            saved.append(dict(mode=mode,span=span,columns=len(cols),conditional=cond.tolist(),
                             support=np.bincount(comp[use],minlength=l).tolist(),n=int(use.sum())))
    out[-1]=out[:-1].mean(0)
    assert np.isfinite(out).all()and np.max(np.ptp(out,axis=-1))<=BOUND+1.e-5
    return dict(ids=z['ids'],ix=z['ix'],shifts=out,active=valid),dict(cases=saved,
        n=n,cut=int(z['times'].min()),last=int(max(h['end'])),past=digest(h['ids'].tolist()))


def mark(s):return HOME/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),stage=s,trigger=sha(sensors(s)),prior=sha(support_mark(s)),
            types=metadata(),modes=list(MODES),seed=SEED,seeds=list(SEEDS),bound=BOUND,
            helpers=[sha(Path(m.__file__))for m in (value_immediate,value_casebook)])


def build(s):
    f=mark(s);tic=monotonic();params=cfg(s)
    if f.exists():
        for t in TASKS:verify(t,s)
        return
    assert not (OUT/'frozen.json').is_file()
    files={}
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        if not q.exists():
            start=monotonic();d,m=summary(t,s)
            if not p.exists():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in d.items():np.testing.assert_array_equal(src[k],v)
            publish(q,dict(cfg=params,info=m,file=sha(p),seconds=monotonic()-start,utc=utc()))
        r=read(q)
        assert r['cfg']==params and r['file']==sha(p)
        files[t]=sha(q)
    publish(f,dict(cfg=params,files=files,seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,round(monotonic()-tic,2))


@lru_cache(14)
def verify(t,s):
    f=mark(s);q=f.parent/(t+'.json');p=q.with_suffix('.npz');m=read(f);r=read(q)
    assert m['cfg']==r['cfg']==cfg(s) and sha(q)==m['files'][t]and sha(p)==r['file']
    z,d=load(t,s)
    with np.load(p,allow_pickle=False)as src:u=dict(src)
    for k in ('ids','ix'):np.testing.assert_array_equal(u[k],z[k])
    assert r['info']['last']<r['info']['cut']==z['times'].min()
    return u


def evidence(t,s,mode,old=0):
    z,d=load(t,s)
    if mode=='direct':return changes(d,BASIC,old)
    a=verify(t,s)
    active=a['active'][old]&d['available'][old]
    return a['shifts'][MODES.index(mode),old].astype(float),active


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=STAGES)
    for s in p.parse_args().stage:build(s)
