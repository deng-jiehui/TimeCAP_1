"""Is a second, independent report worth asking for? No calibration outcomes or new LLM calls."""
from value_queryscope import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,Counter,base,FOLDER,LIBRARY,CATALOG,RECEIPT,fit,
    eligible,prior,combine,indices,subset_,pay,MAXIMUM,ENOUGH,TOL,incidence,values,source,CLOSE,TRAIN)
from value_queryauction import panels
from value_assimilate import RIDGE,MIN
from value_replyloss import select
from itertools import combinations
import value_queryauction,value_queryscope,value_eventsense,value_assimilate,value_replyloss

ROOT=FOLDER/'relations'
RAWDATA=LIBRARY/'relations'
CERT=ROOT/'check.json'
CHUNK=160
SINGLE='individual'
ADD='add'
CROSS='joint'
PRODUCT='product'
MODES=(SINGLE,ADD,CROSS,PRODUCT)
PARTS=('origin','follow')


def separate(fields):
    source=[set(r['sources'])for r in fields]
    return np.array([(j,h)for j,h in combinations(range(len(fields)),2)
                     if source[j] and source[h] and source[j].isdisjoint(source[h])],int).reshape(-1,2)


def inputs(t,z,ask=None):
    v,m=panels(t)
    if ask is None:ask=np.ones((len(z['times']),len(m)),bool)
    i=indices(t,z)
    np.testing.assert_equal(v['time'][i],z['times'])
    receipt=source.selected(v,i,ask,m)
    assert not np.any(receipt['seen']&~ask)
    return m,values(v,i,receipt),receipt


def innovations(train,z,a,b,m):
    assert train['end'].max()<z['times'].min()
    cover=incidence(m,a.shape[1]).astype(float)
    x,n=source.innovation(train['p'].mean(0),a,z['p'].mean(0),b,cover)
    assert x.shape==n.shape==(len(a)+len(b),len(m))and np.all(np.isfinite(x))
    assert not np.any(x[n==0])
    return x,n>0


def design(x,valid,pair,mode):
    if mode==SINGLE:
        idx=pair.ravel()
        return x[:,idx,None],valid[:,idx]
    assert mode in MODES
    i,j=pair.T
    ok=valid[:,i]&valid[:,j]
    a,b=x[:,i]*ok,x[:,j]*ok
    cols=[a,b]if mode!=PRODUCT else []
    if mode!=ADD:cols.append(a*b)
    return np.stack(cols,axis=-1),ok


def fisher(p,y,X,observed):
    n,k=p.shape
    assert X.shape[:2]==observed.shape and np.all(np.isfinite(X))and len(X)>=n
    assert n==len(y)and np.all((y>=0)&(y<k))
    assert not X[~observed].any()
    x=X[:n]
    g=x.shape[1];w=x.shape[-1];dim=w*k
    m=np.eye(k)[None]*p[:,None,:]-p[:,:,None]*p[:,None,:]
    h=np.empty((g,w,k,w,k))
    for a in range(w):
        for b in range(a+1):
            mat=((x[:,:,a]*x[:,:,b]).T@m.reshape(n,-1)).reshape(g,k,k)
            h[:,a,:,b,:]=mat
            h[:,b,:,a,:]=mat
    grad=(x.reshape(n,-1).T@(np.eye(k)[y]-p)).reshape(g,dim,1)
    coef=np.linalg.solve(h.reshape(g,dim,dim)+RIDGE*np.eye(dim),grad).reshape(g,w,k)
    coef[observed[:n].sum(0)<MIN]=0.
    d=np.einsum('nlm,lmk->nlk',X[n:],coef)
    assert np.max(np.abs(d.sum(-1)),initial=0.)<1.e-7
    delta=d/np.maximum(1.,np.max(abs(d),axis=-1,keepdims=True)/MAXIMUM)
    return delta,coef


def estimate(a,b,x,ok,pair,mode):
    parts=[]
    n=len(a['times'])
    for start in range(0,len(pair),CHUNK):
        X,obs=design(x,ok,pair[start:start+CHUNK],mode)
        delta,coef=fisher(a['p'].mean(0),a['y'],X,obs)
        assert len(delta)==len(b['times'])
        parts.append(dict(change=delta,coef=coef,read=obs[n:],support=obs[:n].sum(0)))
    return {k:np.concatenate([p[k]for p in parts],axis=1 if k in ('change','read')else 0)
        for k in parts[0]}


def steps(z):
    left,right=base.split_times(z)
    c=np.flatnonzero(z['phase']==1)
    closed=z['end']<z['times'][c[0]]
    a,b=np.flatnonzero(left&closed),np.flatnonzero(right&closed)
    h=np.flatnonzero(closed)
    assert np.isin(np.r_[a,b],h).all()and not np.isin(h,c).any()
    return ((a,b),(h,c))


def diagnostic(t):
    z=combine(t)
    if t not in eligible():return None
    m,u,r=inputs(t,z)
    pair=separate(m)
    if not len(pair):return None
    ids=np.arange(len(m),dtype=int)[:,None]
    result=dict(pair=pair,ids=z['ids'],support=np.sum(r['seen'],0))
    series={}
    for num,(h,j)in enumerate(steps(z)):
        train,b=select(z,h),select(z,j)
        assert train['end'].max()<b['times'].min()
        x,ok=innovations(train,b,u[h],u[j],m)
        tag=PARTS[num]+'_'
        result[tag+'sample']=j
        result[tag+'through']=train['end'].max()
        facts={}
        for mode in MODES:
            chunk=estimate(train,b,x,ok,ids if mode==SINGLE else pair,mode)
            g=pay(b,chunk['change'])
            key=tag+mode+'_'
            for name in ('brier','net','active'):
                result[key+name]=g[name].sum(0)
            result[key+'count']=chunk['read'].sum(0)
            result[key+'support']=chunk['support']
            facts[mode]=g['brier']
            assert not np.any((abs(g['net'])>0)&~chunk['read'])
        # Deletion on identical dates does not impute a missing report with a past issue.
        for side,col in enumerate(pair.T):
            single=facts[SINGLE][:,col]
            result[tag+'remove_'+str(1-side)]=np.sum(facts[CROSS]-single,axis=0)
    return result


def certificate():
    return dict(code=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,ridge=RIDGE,minimum=MIN,cap=MAXIMUM,
          modes=list(MODES),sources=sha(CATALOG),lists=sha(RECEIPT),parts=list(PARTS),block=CHUNK,
          description='earlier half calibration, later fit check only. No tail or calibration scoring.',
          older=[sha(Path(m.__file__))for m in (value_assimilate,value_eventsense,value_queryscope,
                                             value_queryauction,value_replyloss)])


def data(t):
    f=ROOT/(t+'.json');v=read(f)
    assert v['cfg']==certificate()
    if not v['file']:return None
    p=RAWDATA/(t+'.npz')
    assert v['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:return dict(a)


def rows(t,d):
    if d is None:return
    code='origin_';last='follow_'
    cross=d[code+'joint_brier'];pure=d[code+'add_brier']
    fav=(d[code+'joint_support']>=MIN)&(d[code+'joint_count']>=MIN)
    good=fav&(cross>0.)&(cross>pure)&(d[code+'remove_0']>0.)&(d[code+'remove_1']>0.)
    future=d[last+'joint_brier']
    for group,ids in [('origin_covered',fav),('origin_positive',good)]:
        if not ids.any():continue
        yield dict(task=t,decision=group,actions=int(ids.sum()),all=len(ids),
            origin_joint=float(cross[ids].mean()),follow_joint=float(future[ids].mean()),
            past_over_add=float((cross-pure)[ids].mean()),
            future_over_add=float((future-d[last+'add_brier'])[ids].mean()),
            better_after=int((ids&(future>d[last+'add_brier'])).sum()),
            plus_again=int((ids&(future>0.)&(future>d[last+'add_brier'])&
                   (d[last+'remove_0']>0.)&(d[last+'remove_1']>0.)).sum()))
    for mode in MODES:
        first=code+mode+'_'
        seq=np.flatnonzero((d[first+'support']>=MIN)&(d[first+'count']>=MIN))
        if not len(seq):continue
        s=seq[np.argmax(d[first+'brier'][seq])]
        yield dict(task=t,decision=mode,selected=int(s),actions=1,all=len(seq),
           n1=len(d['origin_sample']),n2=len(d['follow_sample']),
           origin_joint=float(d[first+'brier'][s]),follow_joint=float(d[last+mode+'_brier'][s]),
           follow_net=float(d[last+mode+'_net'][s]),follow_count=int(d[last+mode+'_count'][s]))


def check():
    start=monotonic();fit();cfg=certificate();f=CERT
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};logs=[]
        for t in TASKS:
            p=ROOT/(t+'.json');dest=RAWDATA/(t+'.npz')
            if not p.exists():
                d=diagnostic(t)
                if d is not None:write_file(dest,d)
                publish(p,dict(cfg=cfg,file=sha(dest)if d is not None else ''))
            files[t]=sha(p)
            logs+=list(rows(t,data(t)))
            print(utc(),t,len(logs),flush=True)
        keys=list(dict.fromkeys(key for row in logs for key in row))
        publish(f,dict(cfg=cfg,files=files,lines=table(f.with_suffix('.csv'),
               [{k:v.get(k,'')for k in keys}for v in logs]),utc=utc(),seconds=monotonic()-start))
    m=read(f)
    assert cfg==m['cfg']and sha(f.with_suffix('.csv'))==m['lines']
    for t,name in m['files'].items():assert sha(ROOT/(t+'.json'))==name
    return m


if __name__=='__main__':ArgumentParser(description=__doc__).parse_args();print(utc(),check()['seconds'])
