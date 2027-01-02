"""Measure how much of a new report can be anticipated from the existing forecast and its calendar."""
from value_daytrade import (np,Path,sha,digest,read,publish,table,monotonic,utc,lru_cache,ArgumentParser,
    BASE,DEPOT,SEED,SEEDS,TASKS,DAY,SEAL,PROOF,TRAIN,CLOSE,FINAL,PRESET,PROPOSE,FOUNDATION,LATER,
    VALID,CHECK,TURN,WARMUP,SPLITS,BLIND,WHOLE,ACTS,STATIC,RIDGE,TOL,EPSILON,REGULARIZATION,MAXIMUM,
    MIN,profile,paid,proof,dialog,scores_file,prior,responses,stack,join,condition,collapse,exposure,
    apply,pay,meta,vectors,index,write_file,part,portion,vi,eligible)
import value_daytrade,value_dayanswer,value_linebook
from scipy.linalg import solve

ROOT=BASE/'information'
STORE=DEPOT/'information'
DONE=ROOT/'screen.json'
LITERAL='literal'
READING='reading'
QUALIFIED='readable'
SEMANTIC='semantic'
COMBINED='joint'
ALL='all_passages'
MODES=(LITERAL,READING,QUALIFIED,SEMANTIC,COMBINED,ALL)
CYCLE=365.2425
# Three interpreters with an independent abstention. Unvetoed encodings are diagnostics.
VETO=(LITERAL,READING,SEMANTIC,COMBINED)


def calendar(z):
    p=z['p'].mean(0)
    t=z['times']/DAY
    u=2*np.pi*t[:,None]/np.array([7.,CYCLE])
    return np.column_stack((condition(p),np.cos(u),np.sin(u)))


def adjust(x,g,w):
    d=np.diag([EPSILON]+[REGULARIZATION]*(g.shape[1]-1))
    return solve((g.T*w)@g+d,(g.T*w)@x,assume_a='pos')


def unconfounded(z,x,w):
    # Keep valid slots only and orthogonalize inputs and residuals on the same strictly older window.
    i,j=np.nonzero(w)
    p=z['p'].mean(0)
    phi=calendar(z)[i]
    base=np.eye(p.shape[-1])[z['y'][i]]-p[i]
    v=w[i,j]
    features=x[i,j].astype(float)
    a=adjust(features,phi,v)
    b=adjust(base,phi,v)
    u=features-phi@a
    rms=np.sqrt((v[:,None]*u**2).sum()/max(v.sum(),1.))
    return a,rms,u,base-phi@b,v


def solve_slope(u,r,v):
    # Equivalent primal and dual ridge solutions. The same date contributes total weight <= 1.
    root=np.sqrt(v)[:,None]
    x=u*root;y=r*root
    n,k=x.shape
    if n<k:
        return x.T@solve(x@x.T+RIDGE*np.eye(n),y,assume_a='pos')
    return solve(x.T@x+RIDGE*np.eye(k),x.T@y,assume_a='pos')


def bounded(q):
    d=q-q.mean(-1,keepdims=True)
    return d/np.maximum(1.,np.abs(d).max(-1,keepdims=True)/MAXIMUM)


def remove_known(z,coeff,scale,x):
    return (x-(calendar(z)@coeff)[:,None])/scale


def fit_response(z,fields,exposed):
    ok=(exposed>0).any(1)
    k=z['p'].shape[-1];n=int(ok.sum())
    model=dict(n=n,end=int(z['end'].max()),classes=k)
    if n<MIN:return model
    left=[];proj=[]
    for x in fields:
        a,scale,u,r,v=unconfounded(z,x,exposed)
        if scale<=EPSILON:return model
        left.append(u/scale)
        proj.append((a,scale))
    x=np.column_stack(left)/np.sqrt(len(left))
    return model|dict(slope=solve_slope(x,r,v),project=proj)


def correction(model,z,fields,ok):
    assert int(z['times'].min())>model['end']
    k=model['classes']
    if 'project'not in model:return np.zeros((*ok.shape,k))
    # Convert a probability residual to a centered logit shift at the uniform point.
    # The withheld age, calendar and forecast predictors are never added as independent corrections.
    v=[remove_known(z,a,scale,y)for (a,scale),y in zip(model['project'],fields,strict=True)]
    x=np.concatenate(v,axis=-1)/np.sqrt(len(v))
    return np.where(ok[:,:,None],bounded(k*(x@model['slope'])),0.)


def phrases(h,s):
    # Use the vector of exactly the central published passage chosen by the search.
    g=index()
    ref,matrix=vectors(s)
    n,m=h['match'].shape
    ok=h['match']>=0
    j=g['key'][h['match'][ok]]
    ptr=ref[j]
    assert np.all(ptr>=0)
    x=np.zeros((n,m,matrix.shape[-1]),dtype=matrix.dtype)
    x[ok]=matrix[ptr]
    return x


def features(h,x,mode):
    assert mode in MODES and mode!=LITERAL
    _,g=collapse(h['rating'],BLIND)
    use=g['direct']if mode in VETO else g['hit']
    if mode in (SEMANTIC,ALL,COMBINED):
        fields=[x]
        if mode==COMBINED:fields.append(h['rating'])
        # A paragraph can be contained in the same 880-character window as another.
        tokens=np.where(use,h['match'].astype(str),'')
    else:
        fields=[h['rating']]
        tokens=np.where(use,h['key'],'')
    return fields,use,tokens


def old(t,k):
    a=SPLITS[:SPLITS.index(k)]if k in SPLITS else SPLITS
    z=stack(*(prior(t,v)for v in a))
    h=join(*(responses(t,v,PRESET)for v in a))
    assert np.all(h['stamp']<z['times'][:,None])
    return z,h


def bank(t,k):
    z,h=old(t,k);x=phrases(h,TRAIN)
    m={LITERAL:profile(t,k)}
    for mode in MODES[1:]:
        f,_,token=features(h,x,mode)
        m[mode]=fit_response(z,f,exposure(token))
    return m


def transform(z,h,s,m,models):
    assert np.all(h['stamp']<z['times'][:,None])
    if m==LITERAL:
        prior_=apply(z,h,models[m])
        return prior_['shift'],prior_['direct']
    fields,ok,_=features(h,phrases(h,s)if m in (SEMANTIC,ALL,COMBINED)else None,m)
    return correction(models[m],z,fields,ok),ok


def record(t,k,label,models):
    z=prior(t,k);h=responses(t,k,label)
    arms=STATIC if label==PRESET else ACTS
    outputs={};summary=[]
    for m in MODES:
        delta,ok=transform(z,h,TRAIN,m,models)
        g=pay(z,delta)
        if k==TURN and m==LITERAL:
            r=dialog(label,t)
            for a in ('active','brier','net'):np.testing.assert_array_equal(g[a],r[a])
        assert not g['active'][~ok].any()
        for j,action in enumerate(arms):
            change=g['net'][:,j]
            summary.append(dict(task=t,stage=k,source=label,arm=action,mode=m,
               n=len(z['ids']),documents=int((h['match'][:,j]>=0).sum()),accepted=int(ok[:,j].sum()),
               altered=int(g['active'][:,j].sum()),gain=float(g['brier'][:,j].sum()),
               net=float(change.sum()),advantage=int(sum(change>0)),harm=int(sum(change<0))))
        outputs[m]=delta
    return dict(ids=z['ids'],**outputs),summary


def scope():
    return dict(owner=sha(Path(__file__)),features=list(MODES),ridge=RIDGE,calendar=CYCLE,
            filter=list(VETO),regularization=REGULARIZATION,ceiling=MAXIMUM,minimum=MIN,seed=SEED,seeds=list(SEEDS),
            previous=[sha(proof(l))for l in (PRESET,PROPOSE)],replies=sha(scores_file(PRESET,LATER)),
            source=sha(meta(TRAIN)),model=vi.EMB.name,clock=sha(PROOF),prior=sha(SEAL),
            scripts=[sha(Path(v.__file__))for v in (value_daytrade,value_dayanswer,value_linebook)])


def paths(t):return ROOT/(t+'.json'),STORE/(t+'.npz')


def screen():
    tic=monotonic();cfg=scope()
    if not DONE.exists():
        report=[];store={}
        for t in TASKS:
            f,p=paths(t)
            if not f.exists():
                pack={};summary=[]
                for k in (TURN,VALID,CHECK):
                    models=bank(t,k)
                    for label in ((PRESET,PROPOSE)if k==TURN else (PRESET,)):
                        x,recs=record(t,k,label,models)
                        summary+=recs;pack.update({k+'_'+label+'_'+j:a for j,a in x.items()})
                write_file(p,pack)
                publish(f,dict(spec=cfg,table=summary,file=sha(p)))
            a=read(f)
            assert a['spec']==cfg and a['file']==sha(p)
            store[t]=sha(f);report+=a['table']
            print(utc(),t,round(monotonic()-tic,1),flush=True)
        publish(DONE,dict(spec=cfg,files=store,table=table(DONE.with_suffix('.csv'),report),
                   seconds=monotonic()-tic,utc=utc()))
    v=read(DONE)
    assert v['spec']==cfg and v['table']==sha(DONE.with_suffix('.csv'))


def audit(t):
    d=read(DONE)
    f,p=paths(t)
    assert d['spec']==scope()and d['files'][t]==sha(f)and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as x:return dict(x)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['screen'])
    parser.parse_args()
    screen()
