"""Time-ordered candidate forecasts with fixed 9B nominations and no source routing."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import ExtraTreesRegressor,RandomForestClassifier
from sklearn.decomposition import PCA
from delta_config import (OUT,HISTORY,PLAN,LOCK,SEEDS,TASKS,STAGES,PRE,sha,read,utc,check,
                           split,time_indices,old,receipt,checkpoint,seal,matrix,publish)
from background import make_task
from density import Density,dynamic
from cohort import CONFIG
from scores import table,matrices,permutation
from check_base import vote
from effects import training
from batch_decision import Engine

NAMES=("semantic","distribution","classifier","mixed","half","stable","elastic")


def standardize(a,m):
    # Only the support determines imputations, normalisation and text directions.
    mask=np.isfinite(a[:m]).sum(0)>1
    a=a[:,mask].copy()
    loc=np.nanmedian(a[:m],axis=0)
    a=np.where(np.isfinite(a),a,loc)
    z=(a-loc)/np.maximum(1.e-8,a[:m].std(0))
    return np.clip(z,-6.,6.)


def predictors(d,m,tools):
    panel=[d.cuts,d.h,dynamic(d.x)]
    # Relative change and level of each of the fixed reports at release time.
    for j in tools:
        x=d.tools[j]
        panel.extend([x,np.diff(x,axis=0,prepend=x[:1])])
    fields=standardize(np.hstack(panel),m)
    words=d.words
    pca=PCA(n_components=min(8,m-1),svd_solver="full")
    return np.hstack([fields,standardize(pca.fit(words[:m]).transform(words),m)])


def normalized(p):
    q=np.maximum(1.e-7,p)
    return q/q.sum(-1,keepdims=True)


def vote_density(d,m,train,query,idx,seed):
    # Leaf weights encode a distribution of *future increments*. Integrate the
    # same local distribution up to the actual current decision boundaries.
    z=d.target[:m]
    label=np.eye(d.k)[d.y[:m]]
    med=np.median(z)
    sd=max(np.std(z),.01)
    center=np.clip((z-med)/sd,-4,4)
    outcome=np.column_stack([center,np.abs(center),label])
    size=max(4,int(np.sqrt(m)/2))
    regression=ExtraTreesRegressor(n_estimators=160,max_features=.32,min_samples_leaf=size,
              random_state=seed,n_jobs=1).fit(train,outcome)
    weight=np.zeros((len(idx),m))
    for tree in regression.estimators_:
        memberships=(tree.apply(query)[:,None]==tree.apply(train)[None,:])
        weight+=memberships/memberships.sum(axis=1,keepdims=True)
    weight/=len(regression.estimators_)
    np.testing.assert_allclose(weight.sum(axis=1),1.,atol=1e-10)
    # Scale by training spread. This kernel does not require task identifiers.
    spread=np.sqrt(np.maximum(0,weight@(z*z)-(weight@z)**2))
    bandwidth=(.12*sd+.08*spread).clip(1.e-7)
    cdf=ndtr((d.cuts[idx,:,None]-z[None,None,:])/bandwidth[:,None,None])
    prob=(cdf*weight[:,None]).sum(2)
    local=normalized(np.diff(prob,axis=1,prepend=0.,append=1.))
    # Separate direct classification comparator, same information and budget.
    clf=RandomForestClassifier(n_estimators=160,max_features=.28,min_samples_leaf=size,
         random_state=seed,n_jobs=1,criterion="entropy").fit(train,d.y[:m])
    result=np.zeros_like(local)
    result[:,clf.classes_.astype(int)]=clf.predict_proba(query)
    return local,normalized(result)


def bank(anchor,reg,clf):
    avg=(reg+clf)/2
    # An equal combination, a conservative update, and a smooth interpolation
    # which trusts the ordered-threshold posterior more when its margin is large.
    weight=(1.-np.max(anchor,axis=2,keepdims=True))*.65
    result=np.stack([anchor,reg,clf,avg,.5*(anchor+avg),.75*anchor+.25*avg,
                     (1.-weight)*anchor+weight*avg])
    np.testing.assert_allclose(result.sum(-1),1.,rtol=0,atol=1e-9)
    return result


def one(stage,t):
    start=monotonic()
    path,done=checkpoint(stage,t,"background")
    if done:
        assert read(path.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    if stage=="paper":
        assert read(LOCK)["code"]["background_bank.py"]==sha(Path(__file__))
    # make_task never returns held-out labels, even in paper mode.
    d,q=make_task(t,"cal" if stage=="policy" else stage)
    rec=read(HISTORY/"cal/background"/(t+".json"))
    fixed=rec["choice"]["semantic"]
    tools=tuple(d.names.index(s) for s in fixed)
    assert len(tools)==2
    a,b,n=split(t)
    if stage=="policy":
        m=a-1
        idx=np.arange(a,n)
    else:
        m=d.m
        idx=q.ix
    assert m<min(idx) and m<=len(d.y)
    assert all(np.isfinite(d.tools[j][:m]).any() for j in tools)
    # The two sources must be available, not silently replaced or counted as present.
    avail=q.available[idx][:,list(tools)]
    assert (avail>0).all() and np.all(avail<=d.cutoff[idx,None])
    with receipt(stage,t) as f:
        ids=f["ids"]
        np.testing.assert_array_equal(ids,q.ids[idx])
        np.testing.assert_array_equal(f["times"],d.cutoff[idx])
        dates=f["dates"]
        if stage=="policy":
            baseline=np.stack([Density(d,m,s,CONFIG).posterior(idx,tools) for s in SEEDS])
            warm_fit=max(5,3*m//5-1)
            warm_rows=np.arange(max(m-64,warm_fit+1),m)
            warm=Density(d,warm_fit,None,CONFIG).posterior(warm_rows,())
        else:
            baseline=f["semantic"]
            warm=f["warm"]
    x=predictors(d,m,tools)
    models=[vote_density(d,m,x[:m],x[idx],idx,s) for s in SEEDS]
    pp=bank(baseline,*map(np.stack,zip(*models)))
    assert np.isfinite(pp).all() and np.min(pp)>=0.
    if stage!="policy":
        z=old(stage,t,"predictions")
        np.testing.assert_array_equal(baseline,z["p"][list(z["arms"]).index("semantic")])
    args=dict(ids=ids,dates=dates,times=d.cutoff[idx],warm=warm,seeds=SEEDS,arms=NAMES,p=pp)
    seal(path,stage,t,args,__file__,fields=fixed,fit=m,trees=160,columns=x.shape[1],min_leaf=max(4,int(np.sqrt(m)/2)),
         setup=sha(PLAN),seconds=monotonic()-start)
    print(utc(),stage,t,m,len(ids),round(monotonic()-start,2),flush=True)


def preflight():
    start=monotonic()
    dest=OUT/"screen.json"
    if dest.exists():
        assert sha(OUT/"screen.csv")==read(dest)["file"]
        return
    initial=check()
    rows=[]
    eligible=[]
    for t in TASKS:
        z=matrix("policy",t,"background")
        ix=time_indices(t,"check")
        past=time_indices(t,"learn")
        y=training(t,"policy")[ix]
        p=z["p"][0,:,ix].transpose(1,0,2)
        h=z["p"][0][:,past].mean(0)[-64:]
        action=Engine(h,p).decide(p[None])[0]
        k=p.shape[-1]
        pred=vote(action,k)
        info=permutation(y,pred,k)
        f1,kap,ba,_=matrices(y,pred[None],k,np.ones((1,len(y))))[0,0]
        informed=(info["role"]=="informative" and kap>0 and t in initial["eligible"])
        # Small intervals are diagnostics only.
        if informed and len(y)>30:
            eligible.append(t)
        rows.append(dict(task=t,n=len(y),f1=f1,kappa=kap,balanced_accuracy=ba,**info,
                         old_eligible=t in initial["eligible"],rank=t in eligible))
        print(t,"preflight",round(kap,4),round(ba,4),info["permutation_p"],t in eligible,flush=True)
    fp=table(OUT/"screen.csv",rows)
    publish(dest,dict(eligible=eligible,file=fp,source=sha(PLAN),seconds=monotonic()-start,
                    code=sha(Path(__file__)),utc=utc()))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stages",nargs="+",choices=STAGES)
    args=parser.parse_args()
    check()
    for s in args.stages:
        for t in TASKS:
            one(s,t)
        if s=="policy":
            preflight()
