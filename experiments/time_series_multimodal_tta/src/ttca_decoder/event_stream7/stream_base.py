"""Fit the unchanged two-field reference before any agent calls. One-way prefix reads."""
from stream_config import *
from unittest.mock import patch
import baseline
from audit_fit import prefix
from density import Density
from cohort import CONFIG
from batch_decision import Engine
from decision_credit import coefficients
from check_base import vote,stats
from scores import permutation,matrices,table
from registry import library


def support(t):
    # The earlier loader receives an exclusively shorter prefix and never loads review labels.
    with patch.object(baseline,"parts",parts):
        d,ids,dates,ends=baseline.inputs(t)
    assert len(d.y)==parts(t)[1].stop and len(d.x)==parts(t)[2].stop
    assert np.isfinite(d.target).all() and len(d.target)==len(d.y)
    return d,ids,dates,ends


def labels(t,phase):
    if phase=="review":
        assert SEAL.exists() and not SCORE.exists() and read(SEAL)["base"]==sha(SCREEN)
        assert read(SEAL)["review_labels"]==False
    ix=rows(t,phase)
    return prefix(baseline.get_input(t),"train_y",int(ix[-1])+1).reshape(-1)[ix].astype(int)


def prob(d,fit,ix):
    p=np.stack([Density(d,fit,s,CONFIG).posterior(ix,(0,1)) for s in SEEDS])
    assert np.all(p>0) and np.isfinite(p).all()
    # Keep enough observations for the eight-column PCA on tiny practice prefixes.
    warm_n=max(CONFIG.text_dim+1,3*fit//5-1)
    assert warm_n+1<fit
    recent=np.arange(max(fit-64,warm_n+1),fit)
    warm=Density(d,warm_n,None,CONFIG).posterior(recent,())
    engine=Engine(warm,p)
    off,slope=coefficients(engine,p)
    pred=(off+slope*p).argmax(-1)
    np.testing.assert_array_equal(pred,engine.decide(p[None])[0])
    return p,pred,off,slope


def one(t):
    file=BASE/(t+".npz")
    index=file.with_suffix(".json")
    if index.exists():
        q=read(index)
        if q["code"]!=sha(Path(__file__)):
            assert q["code"]=="5213d04b2e030938979d1716f42cbe477b2dc94b96d7dc2798459d8b8187d02b"
            assert 3*(3*parts(t)[0]//5-1)//5-1>=CONFIG.text_dim+1
        assert q["partition"]==sha(PARTITION) and sha(file)==q["data"]
        return q["metrics"]
    started=monotonic()
    d,ids,dates,ends=support(t)
    m,a,b=parts(t)
    assert ends[m-1]<d.cutoff[a.start] and ends[a.stop-1]<d.cutoff[b.start]
    n=len(ids)
    fit_start=3*m//5
    assert (d.cutoff[fit_start:]<ends[fit_start:]).all()
    all_p=np.full((len(SEEDS),n,d.k),np.nan)
    all_pred=np.full((len(SEEDS),n),-1)
    offsets=np.full_like(all_p,np.nan)
    slopes=np.full_like(all_p,np.nan)
    # One contiguous practice period, then calibration and review, no random folds.
    for past,ix in ((fit_start-1,np.arange(fit_start,m)),(m,rows(t,"cal")),(a.stop,rows(t,"review"))):
        assert ends[past-1]<d.cutoff[ix[0]]
        p,pred,u,s=prob(d,past,ix)
        all_p[:,ix],all_pred[:,ix],offsets[:,ix],slopes[:,ix]=p,pred,u,s
    ix=rows(t,"cal")
    y=labels(t,"cal")
    np.testing.assert_array_equal(d.y[ix],y)
    v=vote(all_pred[:,ix],d.k)
    f,kappa,ba,acc=matrices(y,v[None],d.k,np.ones((1,len(y))))[0,0]
    detail=stats(y,all_pred[:,ix],all_p[:,ix])
    metrics=dict(task=t,n=len(y),vote_macro_f1=f,kappa=kappa,balanced_accuracy=ba,accuracy=acc,
        seed_mean_f1=detail[:,0].mean(),seed_sd_f1=detail[:,0].std(ddof=1),
        auroc=detail[:,-1].mean() if np.isfinite(detail[:,-1]).all() else None,
        **permutation(y,v,d.k))
    phase=stage(t)
    practice=np.arange(n)
    practice=(practice>=fit_start)&(practice<m)
    key=save_npz(file,ids=ids,dates=dates,times=d.cutoff,end=ends,summary=d.texts,phase=phase,fields=d.names,
             seeds=SEEDS,practice=practice,p=all_p,pred=all_pred,off=offsets,slope=slopes)
    publish(index,dict(partition=sha(PARTITION),code=sha(Path(__file__)),data=key,training=m,
             practice=int(practice.sum()),cal=len(a),review=len(b),fields=list(d.names),metrics=metrics,
             cutoff=[str(dates[0]),str(dates[-1])],seconds=monotonic()-started,utc=utc()))
    print(utc(),t,metrics,flush=True)
    return metrics


def load(t):
    file=BASE/(t+".npz")
    note=file.with_suffix(".json")
    assert read(SCREEN)["files"][t]==sha(note) and read(note)["data"]==sha(file)
    with np.load(file,allow_pickle=False) as z:
        return dict(z)


def main():
    start=monotonic()
    register()
    if SCREEN.exists():
        assert read(SCREEN)["partition"]==sha(PARTITION) and read(SCREEN)["code"]==sha(Path(__file__))
        for t in TASKS:load(t)
        return
    result=[one(t) for t in TASKS]
    summary=table(BASE/"calibration.csv",result)
    publish(SCREEN,dict(code=sha(Path(__file__)),partition=sha(PARTITION),metrics=summary,
        files={t:sha(BASE/(t+".json")) for t in TASKS},roles={r["task"]:r["role"] for r in result},
        seeds=SEEDS,seed=SEED,utc=utc(),seconds=monotonic()-start,review_labels=False,endpoint_access=False))


if __name__=="__main__":
    main()
