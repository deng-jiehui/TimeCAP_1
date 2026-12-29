"""Chronological refit inside the former training support, never the paper or prior validation."""
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import os
import numpy as np
from free_config import (PREFLIGHT, OUT, TASKS, WINDOWS, HIST, HISTORY, SPEC, SEEDS, SEED, FREEZE, SCORE,
                         parts, pilot_times, read, sha, digest, publish, utc, save_npz)
from audit_fit import prefix
from cohort import Task, CONFIG
from registry import library, align
from density import Density
from decision_credit import coefficients
from batch_decision import Engine
from check_base import vote, stats
from scores import permutation, matrices, table
import paper_inputs

STAGES=("cal","review")
BASE=PREFLIGHT.parent


def get_input(t):
    src=WINDOWS/"encoder"/(t+".npz")
    assert sha(src)==read(WINDOWS/"preflight.json")["tasks"][t]["sha256"]
    return src


def positions(t,stage):
    assert stage in STAGES
    return np.array(parts(t)[1+STAGES.index(stage)])


def truth(t,stage):
    if stage=="review":
        assert FREEZE.is_file() and not SCORE.exists()
        assert read(FREEZE)["preflight"]==sha(PREFLIGHT)
    ix=positions(t,stage)
    return prefix(get_input(t),"train_y",int(ix[-1])+1).reshape(-1)[ix].astype(int)


def inputs(t):
    src=get_input(t)
    name=t+".json"
    rec=HISTORY/"cal/background"/name
    assert read(rec.parent/"complete.json")["files"][t]==sha(rec)
    fixed=read(rec)["choice"]["semantic"]
    assert len(set(fixed))==2
    m,cal,review=parts(t)
    n=review.stop
    # Strictly earlier labels only, one embargo before the evaluation period.
    until=cal.stop
    k=len(SPEC[t]["classes"])
    vals={a:prefix(src,a,n).ravel() for a in ("ids","dates","texts")}
    with np.load(src,allow_pickle=False) as meta:
        shape=meta["x"].shape[1:]
    vals.update(x=prefix(src,"x",n).reshape(n,*shape),tr=np.arange(until),
                train_y=prefix(src,"train_y",until).ravel(),logits=np.empty((0,k)))
    with patch.object(paper_inputs,"history",return_value=nullcontext(vals)):
        d=paper_inputs.base(t,True)
    assert len(d.y)==until and until<review.start and n<read(WINDOWS/"preflight.json")["tasks"][t]["n_train"]
    vectors=HIST/"vectors"/(t+"_history.npz")
    info=read(vectors.with_suffix(".json"))
    assert info["model"]=="Qwen3-Embedding-0.6B" and info["output"]==sha(vectors)
    np.testing.assert_array_equal(prefix(vectors,"ids",n).ravel(),d.ids)
    feeds,clocks,days=library(False)
    times=clocks[t][:n]
    np.testing.assert_array_equal(days[t][:n],d.dates.astype("datetime64[D]").astype(int)*86400)
    sources=[]
    for f in fixed:
        feed=next(q for q in feeds if q.name==f)
        x,stamp=align(feed,times,days[t][:n])
        assert (stamp<=times).all()
        assert np.all(stamp[cal.start:]>0) and np.isfinite(x[:m]).any()
        sources.append(x)
    task=Task(SPEC[t]["question"],tuple(SPEC[t]["classes"]),d.x,d.h,prefix(vectors,"vector",n),
              d.cuts,vals["texts"],d.target,d.y,tuple(fixed),tuple(sources),times)
    return task,d.ids,d.dates,clocks[t][1:n+1].copy()


def prepare(t,calendar):
    f=BASE/(t+".npz")
    info=f.with_suffix(".json")
    if info.exists():
        rec=read(info)
        assert rec["data"]==sha(f) and rec["code"]==sha(Path(__file__))
        return rec["calibration"]
    start=monotonic()
    d,ids,dates,ends=inputs(t)
    m,cal,review=parts(t)
    assert ends[m-1]<d.cutoff[cal.start] and ends[cal.stop-1]<d.cutoff[review.start]
    ix=np.r_[list(cal),list(review)]
    np.testing.assert_array_equal(calendar,d.cutoff[ix])
    assert (d.cutoff[ix]<ends[ix]).all()
    saved=dict(ids=ids[ix],dates=dates[ix],summary=d.texts[ix],times=d.cutoff[ix],end=ends[ix],
               seeds=SEEDS,fields=d.names,phase=np.repeat(STAGES,[len(cal),len(review)]))
    predictions=[]
    for train,rows in ((m,np.array(cal)),(cal.stop,np.array(review))):
        p=np.stack([Density(d,train,s,CONFIG).posterior(rows,(0,1)) for s in SEEDS])
        assert np.all(p>0) and np.isfinite(p).all()
        # Unchanged rolling classifier. Identical history and class scores in every arm.
        warm_fit=3*train//5-1
        support=np.arange(max(train-64,warm_fit+1),train)
        warm=Density(d,warm_fit,None,CONFIG).posterior(support,())
        engine=Engine(warm,p)
        off,slope=coefficients(engine,p)
        pred=(off+slope*p).argmax(-1)
        np.testing.assert_array_equal(pred,engine.decide(p[None])[0])
        predictions.append(dict(p=p,pred=pred,off=off,slope=slope))
    for k in predictions[0]:
        saved[k]=np.concatenate([x[k] for x in predictions],axis=1)
    c=predictions[0]
    v=vote(c["pred"],d.k)
    y=d.y[list(cal)]
    f1,kappa,ba,accuracy=matrices(y,v[None],d.k,np.ones((1,len(y))))[0,0]
    detail=stats(y,c["pred"],c["p"])
    metrics=dict(task=t,n=len(cal),f1=f1,kappa=kappa,balanced_accuracy=ba,accuracy=accuracy,
                 mean_f1=detail[:,0].mean(),sd_f1=detail[:,0].std(ddof=1),
                 auroc=detail[:,-1].mean() if np.isfinite(detail[:,-1]).all() else None,
                 **permutation(y,v,d.k))
    h=save_npz(f,**saved)
    publish(info,dict(data=h,code=sha(Path(__file__)),calibration=metrics,fields=list(d.names),
                     training=m,cal=len(cal),review=len(review),embargo=2,
                     cal_dates=[str(dates[cal.start]),str(dates[cal.stop-1])],
                     review_dates=[str(dates[review.start]),str(dates[review.stop-1])],
                     endpoint_access=False,review_labels=False,utc=utc(),seconds=monotonic()-start))
    print(utc(),metrics,flush=True)
    return metrics


def load(t):
    f=BASE/(t+".npz")
    a=read(PREFLIGHT)
    assert a["files"][t]==sha(f.with_suffix(".json"))
    assert read(f.with_suffix(".json"))["data"]==sha(f)
    with np.load(f,allow_pickle=False) as z:
        return dict(z)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    if PREFLIGHT.exists():
        check=read(PREFLIGHT)
        assert sha(Path(__file__))==check["code"] and sha(BASE/"calibration.csv")==check["table"]
        for t in TASKS:
            load(t)
        return
    start=monotonic()
    dates=pilot_times()
    rows=[prepare(t,dates[t]) for t in TASKS]
    assert sum(len(parts(t)[1]) for t in TASKS)==375 and sum(len(parts(t)[2]) for t in TASKS)==382
    digest_table=table(BASE/"calibration.csv",rows)
    publish(PREFLIGHT,dict(code=sha(Path(__file__)),table=digest_table,
        files={t:sha(BASE/(t+".json")) for t in TASKS},seeds=SEEDS,permutation_seed=SEED,
        roles={r["task"]:r["role"] for r in rows},fit=1135,cal=375,review=382,embargo=14,
        partition="within 1906 past training supports, 60/20/20 chronological; previously fit, exploratory only",
        endpoint_access=False,review_labels=False,seconds=monotonic()-start,utc=utc()))


if __name__=="__main__":
    main()
