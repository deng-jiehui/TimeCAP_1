"""Partial regression for contemporaneous evidence. All sources share the same fitted map."""
from value_data import (np,SEEDS,SEED,OUT,SETUP,TASKS,sha,read,Path,utc,publish,digest,save_npz,
                        lru_cache,monotonic,DAY,ArgumentParser)
from value_panel import batch,marker,TEXT,TITLE
from value_increment import observed
from value_lessons import frontiers,phases
from value_contrast import logcontrast
from value_moments import temporal
from scipy.sparse import csr_matrix,hstack
from scipy.sparse.linalg import LinearOperator,cg
from sklearn.feature_extraction.text import TfidfVectorizer
from inspect import signature
TOLERANCE="rtol" if "rtol" in signature(cg).parameters else "tol"

DIM=3
PLAN=('reader','dense','terms','both','title')
WEIGHT=10.
SOLVER=1.e-6
DIR=OUT/'conditional_signal'
VOCAB=dict(ngram_range=(1,2),min_df=8,max_features=8000,sublinear_tf=True,norm='l2',dtype=np.float64)
RIDGE=.01


def pad(a):
    return np.pad(a,[(0,0)]*(a.ndim-1)+[(0,DIM-a.shape[-1])])


def rows(z,labels=None):
    """Fit at most once per distinct text exposure. At inference keep even empty and duplicate cases."""
    n,m=z[TEXT].shape[:2]
    k=z['p'].shape[-1]
    present=z['doc']!=''
    if labels is not None:
        distinct=np.array([[key not in ids[:i] for i,key in enumerate(ids)]for ids in z['passage_id']])
        present=present&distinct
        r,j=np.where(present)
    else:
        r,j=np.indices((n,m)).reshape(2,-1)
    p=z['p'].mean(0)[r]
    title=z[TITLE][r,j]
    body=z[TEXT][r,j]
    # Fixed pre-issue and header descriptors. No task identifier or calendar-dependent branch.
    base=temporal(z)[r]
    prior=pad(p)
    meta=np.column_stack((base,prior,prior**2))
    head=pad(title[:,:-1])
    fields=np.column_stack((head,head**2,1-title[:,-1],head*prior))
    v=pad(body[:,:-1])
    s=pad(logcontrast(body,title))
    # Reader response and displacements are normalized in blocks rather than per rare token.
    signal=np.column_stack((v,v-prior*(1.-body[:,[-1]]),v-head,np.tanh(s*.5),
                    (v-head)*prior,v**2,v*head,body[:,-1],body[:,-1]-title[:,-1]))
    text=z['passage'][r,j]
    embedding=z['embedding'][r,j]
    headline=z['headline'][r,j]
    w=np.reciprocal(np.maximum(1.,present.sum(1))[r])
    out=dict(meta=meta,head=fields,reader=signal,term=text,dense=embedding,headline=headline,
             row=r,role=j,w=w,published=z['time'][r,j],clock=z['times'][r])
    if labels is not None:
        out.update(residual=pad(np.eye(k)[labels][r]-p),end=z['end'][r],id=z['ids'][r])
    return out


@lru_cache(2)
def learned(stage,when):
    blocks=[]
    for s in phases(stage):
        for t in read(SETUP)['eligible']:
            matched=observed(s,t,when)
            if matched is not None:blocks.append(rows(*matched))
    packet={k:np.concatenate([b[k]for b in blocks])for k in blocks[0]}
    assert np.max(packet['end'])<when and (packet['published']<packet['clock']).all()
    return packet


def prior(a,kind):
    if kind=='title':return a['meta']
    return np.column_stack((a['meta'],a['head']))


def center(a,b,weights):
    mean=np.average(a,weights=weights,axis=0)
    scale=np.sqrt(np.average((a-mean)**2,axis=0,weights=weights)).clip(min=.05)
    def transform(x):
        return np.column_stack((np.ones(len(x)),(x-mean)/scale))
    return transform(a),transform(b)


def matrices(training,testing,kind,w):
    features=[];apply=[]
    if kind in ('reader','both','title'):
        key='reader' if kind!='title' else 'head'
        a,b=training[key],testing[key]
        mean=np.average(a,axis=0,weights=w)
        norm=np.sqrt(np.average(np.square(a-mean).sum(1),weights=w)).clip(min=.1)
        features.append(csr_matrix((a-mean)/norm));apply.append(csr_matrix((b-mean)/norm))
    if kind in ('dense','both'):
        features.append(csr_matrix(training['dense'],dtype=float))
        apply.append(csr_matrix(testing['dense'],dtype=float))
    if kind in ('terms','both','title'):
        key='term' if kind!='title' else 'headline'
        vec=TfidfVectorizer(**VOCAB)
        features.append(vec.fit_transform(training[key]))
        apply.append(vec.transform(testing[key]))
    return hstack(features,format='csr'),hstack(apply,format='csr')


def solve(u,x,v,y,w,residual,lambda_):
    """Weighted Frisch-Waugh projection with a fixed diagonal stabilizer, in the sparse primal."""
    n,m=x.shape
    reg=RIDGE*np.eye(u.shape[1])
    reg[0,0]=0.
    gain=np.linalg.solve((u.T*w)@u+reg,u.T*w)
    beta=gain@x
    def apply(theta):
        return (x@theta-u@(beta@theta))*w**.5
    def transpose(delta):
        weighted=delta*w**.5
        return x.T@weighted-beta.T@(u.T@weighted)
    operator=LinearOperator((m,m),matvec=lambda a:transpose(apply(a))+lambda_*a,dtype=float)
    coeff=[]
    for col in residual.T:
        right=transpose((col-u@(gain@col))*w**.5)
        if not np.any(right):coeff.append(np.zeros(m));continue
        q,status=cg(operator,right,atol=0.,maxiter=600,**{TOLERANCE:SOLVER})
        if status!=0:raise ValueError(('screened ridge failed',status))
        coeff.append(q)
    coefs=np.stack(coeff,axis=1)
    return y@coefs-v@(beta@coefs)


def infer(train,test,kind):
    w=train['w']
    u,v=center(prior(train,kind),prior(test,kind),w)
    x,y=matrices(train,test,kind,w)
    return solve(u,x,v,y,w,train['residual'],WEIGHT)


def config(stage):
    return dict(stage=stage,source=sha(Path(__file__)),heads=list(PLAN),penalty=WEIGHT,
        input=[sha(marker(s))for s in (*phases(stage),stage)],policy=sha(SETUP),solver=SOLVER,
        seeds=list(SEEDS),fit='deterministic shared regression, no task ID, each case weight one')


def path(stage,t):return DIR/stage/(t+'.npz')


def run(stage):
    start=monotonic()
    flag=DIR/stage/'complete.json'
    source=config(stage)
    if flag.exists():
        assert read(flag)['spec']==source
        for t in TASKS:result(stage,t)
        return
    assert not (OUT/'frozen.json').exists()
    ledger={}
    for when,tools in frontiers(stage).items():
        train=learned(stage,when)
        names={t:rows(batch(t,stage)) for t in tools}
        count=[len(a['w'])for a in names.values()]
        test={k:np.concatenate([a[k] for a in names.values()])for k in next(iter(names.values()))}
        assert train['end'].max()<when<=test['clock'].min()
        print(utc(),when,len(train['w']),len(test['w']),list(names))
        outputs={}
        for kind in PLAN:
            result_file=DIR/stage/'blocks'/(str(when)+'_'+kind+'.npz')
            if result_file.exists():
                with np.load(result_file,allow_pickle=False)as f:
                    assert f['spec'].item()==digest(source)
                    arr=f['arr']
            else:
                arr=infer(train,test,kind)
                save_npz(result_file,spec=digest(source),arr=arr)
            assert np.isfinite(arr).all()
            outputs[kind]=np.split(arr,np.cumsum(count)[:-1])
        for i,t in enumerate(names):
            z=batch(t,stage)
            n,m,k=z[TEXT].shape
            packed={h:outputs[h][i][:,:k-1].reshape(n,m,k-1) for h in PLAN}
            ledger[t]=save_npz(path(stage,t),ids=z['ids'],**packed)
        learned.cache_clear()
    publish(flag,dict(spec=source,files=ledger,seconds=monotonic()-start,utc=utc()))


@lru_cache(14)
def result(stage,t):
    mark=read(DIR/stage/'complete.json')
    p=path(stage,t)
    assert mark['spec']==config(stage) and mark['files'][t]==sha(p)
    with np.load(p,allow_pickle=False)as f:d=dict(f)
    np.testing.assert_array_equal(d['ids'],batch(t,stage)['ids'])
    return d


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    run(p.parse_args().stage)
