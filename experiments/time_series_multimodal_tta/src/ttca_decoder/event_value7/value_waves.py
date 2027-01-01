"""Predict the components of an event from a single issued document. No access to a live target."""
from value_cardsheet import (SHELF,MARK,SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,
       publish,save_npz,table,sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,
       state,training,posterior,load as sheets,select,data,WORDS,frequency,CONTRACT,defaultdict,Counter)
from value_casebook import metadata
from value_data import SPEC,stats,vote
from value_last import receipt
from sklearn.ensemble import ExtraTreesRegressor
import sklearn,value_casebook,value_cardsheet,value_assimilate,value_last,warnings

ROOT=AREA/'waves'
NTREES=96
LEAF=6
MODELS=('complete','component')
EPS=1.e-8
PADS=(1,3)


def summaries(x):
    n,w,p=x.shape
    if w==1:return x[:,0,:]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        a=np.nanmean(x,axis=1)
        b=np.nanmin(x,axis=1);c=np.nanmax(x,axis=1)
        first=np.nanmean(x[:,:w//2],axis=1)
        last=np.nanmean(x[:,w//2:],axis=1)
        return np.concatenate((a,b,c,c-b,first,last,last-first,x[:,0],x[:,-1]),axis=1)


def local(x):
    # Both sides of this window are from the same already published report.
    n,w,p=x.shape
    series=[x]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for pad in PADS:
            r=np.pad(x,((0,0),(pad,pad),(0,0)),constant_values=np.nan)
            windows=np.lib.stride_tricks.sliding_window_view(r,1+2*pad,axis=1)
            series.append(np.nanmean(windows,axis=-1))
        wide=np.nanmean(x,axis=1,keepdims=True)
    series.append(np.broadcast_to(wide,x.shape))
    series.append(np.broadcast_to(np.arange(w,dtype=float)[None,:,None],(n,w,1)))
    return np.concatenate(series,axis=-1)


def inputs(x,y,unit):
    good=np.isfinite(x).any((1,2))
    if unit:
        assert x.shape[:2]==y.shape
        return local(x),y,good
    return summaries(x)[:,None,:],y.max(1,keepdims=True),good


def filling(old,new):
    finite=np.isfinite(old)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(old,axis=0)
    ok=np.isfinite(med)
    assert ok.any()
    varying=(finite.any(0)&~finite.all(0))
    def fn(a):
        values=np.where(np.isfinite(a[:,ok]),a[:,ok],med[ok])
        return np.column_stack([values,np.isfinite(a[:,varying]).astype(float)])
    return fn(old),fn(new)


def run_model(old,y,new,k,unit):
    # One tree ensemble per training seed. A whole issue is absent if no measurements exist.
    n=len(old);rows=np.r_[old,new]
    labels=np.vstack((y,np.zeros((len(new),y.shape[1]),int)))
    x,by,good=inputs(rows,labels,unit)
    visible=good[:n];seen=good[n:]
    width=x.shape[1]
    one=np.eye(k)[by[:n][visible].ravel()]
    pi=(one.sum(0)+1.)/(len(one)+k)
    v=np.broadcast_to(pi,(len(SEEDS),len(new),width,k)).copy()
    if not seen.any()or visible.sum()<MIN or (one.sum(0)>0).sum()<2:
        return v,pi,np.zeros_like(seen),int(visible.sum())
    p=x.shape[-1]
    train,test=filling(x[:n][visible].reshape(-1,p),x[n:][seen].reshape(-1,p))
    for i,seed in enumerate(SEEDS):
        predictor=ExtraTreesRegressor(n_estimators=NTREES,random_state=seed,n_jobs=1,
                min_samples_leaf=LEAF if not unit else LEAF*2,max_features='sqrt')
        pred=predictor.fit(train,one).predict(test).reshape(-1,width,k)
        v[i,seen]=(pred*NTREES+pi)/(NTREES+1.)
    assert np.all(np.isfinite(v))and np.min(v)>0
    np.testing.assert_allclose(v.sum(-1),1.)
    return v,pi,seen,int(visible.sum())


def compute(t,s):
    h,z=history(t,s)
    a,b=h['ix'],z['ix']
    prior=select(t,s,a)
    np.testing.assert_array_equal(prior.max(1),h['y'])
    k=h['p'].shape[1];p=prior.shape[1]
    out=dict(ix=b,ids=z['ids'])
    info=[];items=sheets(t)
    for j,d in enumerate(items):
        x=d['x'][a];u=d['x'][b]
        assert np.all(d['time'][a]<h['times'])and np.all(d['time'][b]<z['times'])
        assert not np.any(np.isfinite(u[d['time'][b]<=0]))
        observed=d['time'][b]>0
        key=str(j)+'_'
        out[key+'receipt']=d['keys'][b];out[key+'observed']=observed
        out[key+'weight']=d['weight'][b]
        use=d['axis']=='prospective'and d['width']==p and p>1
        for mode in MODELS:
            if mode==MODELS[-1]and not use:
                continue
            unit=mode==MODELS[-1]
            prob,pi,ok,n=run_model(x,prior,u,k,unit)
            assert not (ok&~observed).any()
            for tag,y in dict(prob=prob,pi=pi,ok=ok).items():
                out[key+mode+'_'+tag]=y
        info.append(dict(key=d['key'],n=n,units=(p if use else 1),queried=int(sum(observed)),
            verified=int(sum(ok)),underlying=int(sum(d['weight'][b]))))
    return out,dict(task=t,stage=s,history=len(a),n=len(b),last=int(h['end'].max()),
       when=int(z['times'].min()),evidence=info,history_ids=digest(h['ids'].tolist()))


def cfg(s):
    return dict(stage=s,code=sha(Path(__file__)),inputs=sha(MARK),helper=[sha(Path(m.__file__))for m in
          (value_casebook,value_cardsheet,value_assimilate,value_last)],version=sklearn.__version__,
          trees=NTREES,leaf=LEAF,pads=list(PADS),modes=list(MODELS),seed=SEED,seeds=list(SEEDS),
          settlement=metadata(),routine=[sha(receipt(r))for r in STAGES[:STAGES.index(s)+1]])


def mark(s):return ROOT/s/'complete.json'


def run(s):
    tic=monotonic();f=mark(s);spec=cfg(s)
    if f.exists():
        assert read(f)['spec']==spec
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        p=f.parent/(t+'.npz');q=p.with_suffix('.json')
        if not q.exists():
            start=monotonic()
            d,details=compute(t,s)
            if p.exists():
                with np.load(p,allow_pickle=False)as saved:
                    for k,v in d.items():np.testing.assert_array_equal(saved[k],v)
            else:save_npz(p,**d)
            publish(q,dict(spec=spec,report=details,hash=sha(p),utc=utc(),seconds=monotonic()-start))
        a=read(q)
        assert a['spec']==spec and a['hash']==sha(p)
        files[t]=sha(q)
        print(utc(),t,s,len(a['report']['evidence']),round(monotonic()-tic,2))
    publish(f,dict(spec=spec,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def load(t,s):
    f=mark(s);main=read(f);p=f.parent/(t+'.npz');q=p.with_suffix('.json')
    a=read(q);r=a['report'];z=state(t,s)
    assert main['spec']==a['spec']==cfg(s)and main['files'][t]==sha(q)and sha(p)==a['hash']
    assert r['last']<r['when']==z['times'].min()
    with np.load(p,allow_pickle=False)as d:v=dict(d)
    for k in ('ix','ids'):np.testing.assert_array_equal(z[k],v[k])
    info=[]
    for j,item in enumerate(r['evidence']):
        key=str(j)+'_'
        doc={tag:v[key+tag]for tag in ('observed','receipt','weight')}
        variants={}
        for name in MODELS:
            if name==MODELS[-1]and item['units']==1:variants[name]=variants[MODELS[0]];continue
            variants[name]={tag:v[key+name+'_'+tag]for tag in ('prob','pi','ok')}
        info.append(dict(item,**doc,**variants))
    return z,info


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES,nargs='+')
    for s in p.parse_args().stage:run(s)
