"""Learn the reliability of each issued time slot from the matching settled outcome.

No forecasts from after the decision. Fit by expanding windows, never by random overlapping folds.
A forecast valid one day earlier can teach that day's component risk but cannot answer tomorrow's query.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
    training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_backcast import absent,delivery,moved
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,infer,evaluate)
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_purchasestudy import TRIAL as STUDY
from value_stipulate import TRIAL as AUTOMATIC
from value_cardsheet import load as issues,MARK as TABLES
from value_casebook import resolve
from scipy.special import softmax,logit,expit
from itertools import product,chain
import value_cardsheet,value_assimilate,value_casebook,value_trials,value_actionloss
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn import __version__ as SKLEARN
import warnings

HOUSE=OUT/'valid_time'
CLOCK='aligned'
UNITARY='coarse'
MEASURES=(CLOCK,UNITARY)
FORWARD='prospective'
STRIDE=64
FIRST=5
NEED=16
HOUR=DAY//24
TREES=dict(max_iter=35,learning_rate=.08,max_leaf_nodes=7,min_samples_leaf=14,
           l2_regularization=2.,max_features=.8,early_stopping=False,max_bins=63)
METRICS=('mean','peak','last','first','width')
BASE='practice'


def args():
    return dict(code=sha(Path(__file__)),library=sha(TABLES),time=sha(SETUP),negative=sha(STAMP),
        modules=[sha(Path(m.__file__))for m in (value_cardsheet,value_casebook,value_assimilate)],
        seed=SEED,seeds=list(SEEDS),width=STRIDE,start=FIRST,minimum=NEED,sklearn=SKLEARN,
        learner=TREES,summary=list(METRICS),modes=list(MEASURES),labels='fit prefix only, including review inference')


def union(a,b):
    return {k:np.concatenate([a[k],b[k]],axis=int(k in {'p','pred','slope','off'}))
        for k in ['ix','p','pred','off','slope','times','start','end','ids','dates']}


@lru_cache(7)
def prior(t):
    z=union(state(t,'early'),state(t,TRAIN))
    h,b=history(t,CLOSE)
    np.testing.assert_array_equal(z['ix'],h['ix'])
    assert np.all(z['end']<b['times'].min())
    return z


def between(z):
    ix=np.arange(len(z['ix']))
    for i in range(len(ix)//FIRST,len(ix),STRIDE):
        fit=ix[z['end']<z['times'][i]]
        assert np.all(fit<i)
        yield fit,ix[i:i+STRIDE]


def match(start,end,times):
    """Use exact, contiguous settlement clocks. A missing horizon never maps to the closest one."""
    assert (np.diff(start)>0).all() and np.all(end-start==DAY)
    which=np.searchsorted(start,times)
    inside=which<len(start)
    ok=inside.copy()
    ok[inside]&=start[which[inside]]==times[inside]
    return np.where(ok,which,-1)


def summaries(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.concatenate([np.nanmean(x,1),np.nanmin(x,1),np.nanmax(x,1),np.nanstd(x,1),
            x[:,0],x[:,-1],x[:,-1]-x[:,0]],axis=-1)


def features(x,component):
    # Neighbouring entries of the SAME published document, never future observations.
    n,w,m=x.shape
    if w==1:return x
    a=summaries(x)
    if not component:return a[:,None,:]
    phase=np.broadcast_to(np.arange(w,dtype=float)[None,:,None]/w,(n,w,1))
    context=np.concatenate([np.roll(x,1,axis=1),np.roll(x,-1,axis=1)],-1)
    context[:,0,:m]=np.nan
    context[:,-1,m:]=np.nan
    return np.concatenate([x,context,np.broadcast_to(a[:,None,:],(n,w,a.shape[1])),phase],-1)


def frames(t):
    grouped=defaultdict(list)
    for j,row in enumerate(issues(t)):
        grouped[(row['axis'],tuple(row['fields']),row['width'])].append(j)
    return grouped


def forming(t,z,wanted,key,indices,labels):
    axis,fields,w=key
    component=axis==FORWARD
    day,member,feature=[],[],[]
    for j in indices:
        r=issues(t)[j];ok=r['time'][z['ix']]>0
        if component and not labels:
            ok&=(z['start']==z['times'])&(z['end']==z['times']+DAY)
        if not labels:ok&=wanted
        i=np.flatnonzero(ok)
        day.append(i);member.append(np.full(len(i),j,int))
        x=r['x'][z['ix'][i]]
        feature.append(features(x,component))
        if component:assert r['inside'][z['ix'][i]].all()
    days=np.concatenate(day);members=np.concatenate(member)
    xx=np.concatenate(feature);p=xx.shape[1]
    identity=np.eye(len(indices))[np.searchsorted(indices,members)]
    x=np.concatenate([xx,np.repeat(identity[:,None,:],p,1)],2).astype(np.float32)
    if not labels:return days,members,x
    a=resolve(t,CLOSE)
    settled=z['ix'][days]
    if component:
        assert w==24 and a['components'].shape[1]==w
        u=data(t);n=len(a['ids'])
        settled=match(u['start'][:n],u['end'][:n],z['times'][days])
        assert np.all(settled>=0)
    # Identical clock and issuer = same issued receipt. Give it a single vote.
    keep=np.unique(np.column_stack((settled,members)),axis=0,return_index=True)[1]
    order=keep[np.lexsort((members[keep],settled[keep]))]
    ids=settled[order]
    return dict(x=x[order],end=a['ends'][ids],target=a['target'][ids],
           part=a['components'][ids]if component else a['target'][ids,None],settled=ids)


def fit_predict(h,cut,u,k,seed,method):
    earlier=h['end']<cut
    ids=h['settled'][earlier]
    index,group,count=np.unique(ids,return_inverse=True,return_counts=True)
    if len(index)<NEED or not len(u):return
    x=h['x'][earlier];n,w,d=x.shape
    y=h['part'][earlier]if method==CLOCK else np.repeat(h['target'][earlier,None],w,axis=1)
    assert y.shape==x.shape[:2] and h['end'][earlier].max()<cut
    if len(np.unique(y))<2:return
    wt=np.repeat(1./count[group]/w,w)
    np.testing.assert_allclose(wt.sum(),len(index))
    # One independent effective vote per valid time period, even with many publishers.
    model=HistGradientBoostingClassifier(**TREES,random_state=seed)
    model.fit(x.reshape(-1,d),y.ravel(),sample_weight=wt)
    p=np.zeros((len(u),w,k))
    p[:,:,model.classes_]=model.predict_proba(u.reshape(-1,d)).reshape(len(u),w,-1)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(-1),1.)
    return np.stack([p.mean(1),p.max(1),p[:,-1],p[:,0],p.std(1)],axis=1),len(index),int(h['end'][earlier].max())


def marker(t,s):return HOUSE/s/(t+'.json')


def work(t,s):
    clock=monotonic();record=marker(t,s)
    z=prior(t) if s==BASE else state(t,s)
    f=record.with_suffix('.npz')
    config=args()|dict(task=t,stage=s,ids=digest(z['ids'].tolist()))
    if record.exists():
        sig=read(record)
        assert sig['spec']==config and sha(f)==sig['file']
        return
    assert not f.exists()
    k=z['p'].shape[-1];n=len(z['ix']);m=len(issues(t))
    out={a:np.full((len(SEEDS),n,m,len(METRICS),k),np.nan)for a in MEASURES}
    meta=[]
    if t in informative():
        for key,indices in frames(t).items():
            h=forming(t,prior(t),None,key,indices,True)
            days,members,x=forming(t,z,np.ones(n,bool),key,indices,False)
            steps=between(z)if s==BASE else [(None,np.arange(n))]
            for _,block in steps:
                good=np.flatnonzero(np.isin(days,block))
                if not len(good):continue
                i,j=days[good],members[good]
                u=x[good];cut=int(z['times'][block[0]])
                for method in MEASURES:
                    if key[0]!=FORWARD and method==UNITARY:
                        out[method][:,i,j]=out[CLOCK][:,i,j]
                        continue
                    for l,seed in enumerate(SEEDS):
                        r=fit_predict(h,cut,u,k,seed,method)
                        if r is None:continue
                        risk,seen,last=r
                        assert last<cut and np.all(z['times'][i]>=cut)
                        out[method][l,i,j]=risk
                        meta.append(dict(form=list(key[1]),stage=s,start=int(block[0]),days=int(seen),
                                 rows=len(i),last=last,cut=cut,method=method,seed=int(seed)))
    for a,v in out.items():
        assert (np.isfinite(v)==np.isfinite(v[:1,:,:,:1,:1])).all()
    record.parent.mkdir(parents=True,exist_ok=True)
    save_npz(f,**out,ix=z['ix'],ids=z['ids'])
    publish(record,dict(spec=config,file=sha(f),details=meta,utc=utc(),seconds=monotonic()-clock))
    print(utc(),t,s,len(meta),[int(np.isfinite(v[0,:,:,0,0]).sum())for v in out.values()],
           round(monotonic()-clock,2),flush=True)


def lock(s):
    f=HOUSE/s/'complete.json'
    manifest=dict(spec=args(),stage=s,files={t:sha(marker(t,s))for t in TASKS})
    if f.exists():assert read(f)==manifest
    else:publish(f,manifest)
    return f


@lru_cache(21)
def load(t,s):
    f=marker(t,s)
    h=read(f)
    assert h['spec']==args()|dict(task=t,stage=s,ids=h['spec']['ids'])
    assert sha(f.with_suffix('.npz'))==h['file']
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as d:
        assert digest(d['ids'].tolist())==h['spec']['ids']
        return {k:d[k]for k in d}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=(BASE,*PHASES));a=p.parse_args()
    for s in a.stages:
        for t in TASKS:work(t,s)
        lock(s)
