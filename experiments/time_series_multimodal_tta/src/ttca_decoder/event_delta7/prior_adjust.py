"""Calibrate the fixed posterior on early training origins. Never change the archived query context."""
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,log_softmax
from delta_config import OUT,TASKS,PLAN,SEEDS,time_indices,matrix,read,sha,publish,utc,check,digest
from select_base import verified,BASES,ranking,summary
from effects import training
from scores import table
from batch_decision import Engine
from delta_protocol import DESIGN,ensure

CALIBRATORS=("identity","soft_scale","logistic","local","half_local","partial")
ADJUST=OUT/"prior.json"


def coefficients(p,y):
    """One inverse temperature plus centered intercepts regularized toward the identity."""
    x=np.log(np.maximum(p,1e-12))
    one=np.eye(p.shape[1])[y]
    def loss(a):
        v=x*(1+a[0])+a[1:]
        r=softmax(v,axis=1)-one
        return (-(one*log_softmax(v,axis=1)).sum()+4.*(a@a),
                np.r_[np.sum(r*x),r.sum(0)]+8.*a)
    result=minimize(loss,np.zeros(one.shape[1]+1),jac=True,method="L-BFGS-B",
                    bounds=[(-.65,1.)]+[(-1.,1.)]*p.shape[1])
    assert result.success and np.all(np.isfinite(result.x))
    return result.x


def adjust_one(x,p,y,a,name):
    if name=="identity":
        return x
    if name in ("soft_scale","logistic","partial"):
        # This intercept does not separately depend on issue month or task identity.
        intercept=0 if name=="soft_scale" else a[1:]
        z=softmax(np.log(np.maximum(x,1e-12))*(1+a[0])+intercept,axis=1)
        return z if name!="partial" else (x+z)*.5
    assert name in ("local","half_local")
    # A local excess of observed vs expected labels in the fit prefix. Shrink rare neighborhoods.
    w=np.exp(-np.square(np.sqrt(x[:,None])-np.sqrt(p[None])).sum(axis=2)/.045)
    observed=w@np.eye(x.shape[-1])[y]
    expected=w@p
    v=(observed+6.)/(expected+6.)
    z=x*v
    z=z/z.sum(axis=1,keepdims=True)
    return z if name=="local" else (z+x)*.5


def support(t,part):
    rows=time_indices(t,part)
    p=matrix("policy",t,"background")["p"][0][:,rows]
    y=training(t,"policy")[rows]
    return dict(history=p,labels=y,beta=np.stack([coefficients(q,y) for q in p]))


def adjusted(p,warm,model,name):
    def transform(x,j):
        return adjust_one(x,model["history"][j],model["labels"],model["beta"][j],name)
    pp=np.stack([transform(x,j) for j,x in enumerate(p)])
    h=warm if name=="identity" else np.mean([transform(warm,j) for j in range(len(p))],axis=0)
    return pp,h


def tune():
    if ADJUST.exists():
        return confirmed()
    start=monotonic()
    ensure()
    info=verified()
    rows=[]
    for t in read(OUT/"screen.json")["eligible"]:
        m=support(t,"learn")
        ix=time_indices(t,"check")
        x=matrix("policy",t,"background")["p"][0][:,ix]
        h=m["history"].mean(0)[-64:]
        y=training(t,"policy")[ix]
        for name in CALIBRATORS:
            p,warm=adjusted(x,h,m,name)
            pred=Engine(warm,p).decide(p[None])[0]
            rec=summary(y,p,pred)
            rows.append(dict(task=t,arm=name,n=len(y),**rec))
            print(t,name,*(round(rec[q]*100,3) for q in ("f1","auroc","score")),flush=True)
    choice={}
    for release,z in info["release"].items():
        best,grid=ranking(rows,z["eligible"],CALIBRATORS)
        choice[release]=dict(name=best["arm"],grid=grid)
        print("selected",release,best["arm"],flush=True)
    publish(ADJUST,dict(design=sha(DESIGN),base=sha(BASES),grid=table(OUT/"prior_grid.csv",rows),
            choice=choice,code=sha(Path(__file__)),time=utc(),seconds=monotonic()-start))
    return confirmed()


def confirmed():
    c=read(ADJUST)
    assert c["code"]==sha(Path(__file__)) and c["design"]==sha(DESIGN)
    assert c["base"]==sha(BASES) and c["grid"]==sha(OUT/"prior_grid.csv")
    return c["choice"]


if __name__=="__main__":
    tune()
