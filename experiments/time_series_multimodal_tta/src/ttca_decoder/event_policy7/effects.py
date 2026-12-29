"""Learn a publisher-independent event reader, then seal outcomes for possible searches."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import numpy as np
from scipy.special import softmax
from audit_fit import prefix
from study_config import RUN,SPEC,FITS,WINDOWS,PRE,save_npz,read,sha,publish,utc
from trajectories import load
from check_base import receipt
from queries import base_probability


def training(t,part):
    f=WINDOWS/"encoder"/(t+".npz")
    assert sha(f)==read(WINDOWS/"preflight.json")["tasks"][t]["sha256"]
    if part=="pilot":
        return prefix(f,"train_y",int(FITS[t]["fit_reader"])).ravel().astype(int)
    assert part=="policy"
    # Only the earlier training outcomes are available. Never load the paper endpoint.
    lo=FITS[t]["policy_start"]
    hi=int(PRE[t]["fit"])
    path=RUN/part/"branches"/(t+".json")
    assert read(path)["data"]==sha(path.with_suffix(".npz"))
    with receipt(part,t) as z,receipt("cal",t) as cal:
        np.testing.assert_array_equal(prefix(f,"ids",hi).ravel()[lo:],z["ids"])
        assert np.all(z["reveal"]<cal["times"][0])
    return prefix(f,"train_y",hi).ravel()[lo:].astype(int)


def centered(x):
    return x-x.mean(-1,keepdims=True)


def update(base,effect):
    p=softmax(np.log(np.clip(base,1.e-14,1.))+effect,axis=-1)
    return np.where(np.all(effect==0,axis=-1,keepdims=True),base,p)


def branches(x,slots):
    """Evidence at each leaf. A second document changes the state only if it exists."""
    a=x[:,0]
    def plus(j):
        return np.where((slots[:,j]>=0)[:,None],(a+x[:,j])/np.sqrt(2.),a)
    auto=np.where((slots[:,4]>=0)[:,None],(x[:,3]+x[:,4])/np.sqrt(2.),x[:,3])
    return np.stack([a,plus(1),plus(2),auto],axis=1)


class Reader:
    """Identical ridge likelihood ratio estimator for each task, no issuer parameters."""
    def __init__(self):
        src=RUN/"features/vectors.npz"
        assert sha(src)==read(RUN/"features/complete.json")["data"]
        with np.load(src,allow_pickle=False) as z:
            self.docs=z["docs"].astype(np.float64)
        self.ts=np.array([d["ts"] for d in read(RUN/"index/docs.json")])

    def features(self,slot,times):
        keep=slot>=0
        age=(times[:,None]-self.ts[slot])[keep]/3600.
        assert np.all((age>0)&(age<=336))
        weight=1/np.maximum(1,keep.sum(1))[np.nonzero(keep)[0]]
        return np.column_stack([self.docs[slot[keep]],np.exp(-age/24),np.exp(-age/(24*7))]),weight,keep

    def fit(self,t):
        start=monotonic()
        folder=RUN/"pilot"/"reader"
        p=folder/(t+".npz")
        if p.with_suffix(".json").exists():
            return load("pilot",t,"reader")
        z=load("pilot",t)
        y=training(t,"pilot")
        a,w,ok=self.features(z["slots"],z["times"])
        k=len(SPEC[t]["classes"])
        yi=np.eye(k)[y[np.nonzero(ok)[0]]]
        # Residual probability regression. Each origin has unit weight, even if five
        # candidate retrievals are available. No learned offset on a missing result.
        loc=np.average(a,axis=0,weights=w)
        a-=loc
        rate=(np.eye(k)[y].sum(0)+1)/(len(y)+k)
        normal=(a.T*w)@a
        beta=np.linalg.solve(normal+np.eye(normal.shape[0])*6.,(a.T*w)@(yi-rate))
        output=save_npz(p,coef=beta,loc=loc,rate=rate)
        publish(p.with_suffix(".json"),dict(data=output,n=len(y),rows=len(a),ridge=6,
                paths=sha(RUN/"pilot/paths"/(t+".json")),code=sha(Path(__file__)),utc=utc(),
                seconds=monotonic()-start))
        print("past reader",t,len(y),len(a),flush=True)
        return load("pilot",t,"reader")

    def run(self,stage,t):
        now=monotonic()
        r=self.fit(t)
        if stage=="pilot":
            return
        p=RUN/stage/"branches"/(t+".npz")
        if p.with_suffix(".json").exists():
            load(stage,t,"branches")
            return
        z=load(stage,t)
        hidden=load(stage,t,"states")
        with receipt(stage,t) as f:
            base=base_probability(f)
            np.testing.assert_array_equal(z["ids"],f["ids"])
            np.testing.assert_array_equal(hidden["ids"],f["ids"])
        a,_,ok=self.features(z["slots"],z["times"])
        n,k=base.shape
        score=np.zeros((n,5,k))
        score[ok]=np.clip(((a-r["loc"])@r["coef"])/r["rate"],-1.,1.)
        local=branches(centered(score),z["slots"])
        opinion=softmax(hidden["evidence"].astype(float),-1)[...,:k]
        opinion[~ok]=0
        direct=branches(centered(opinion)*2,z["slots"])
        joint=(local+direct)/2
        states=update(base[:,None,:],joint)
        pred=states.argmax(-1)
        assert np.isfinite(states).all()
        ix=z["slots"][:,0]<0
        for i in range(3):
            np.testing.assert_array_equal(states[ix,i],base[ix])
        saved=save_npz(p,ids=z["ids"],base=base,joint=joint,local=local,direct=direct,
                       prob=states,pred=pred,slots=z["slots"],calls=np.column_stack([
                           np.isin(z["status"],["hit","miss","scope","format"])]*3+
                           [z["count"]>0]).astype(int)+np.column_stack([np.zeros(n),ok[:,0],ok[:,0],ok[:,3]]).astype(int))
        parents={kind:sha(RUN/stage/kind/(t+".json")) for kind in ("states","paths")}
        publish(p.with_suffix(".json"),dict(data=saved,inputs=parents,reader=sha(RUN/"pilot/reader"/(t+".json")),
                codes=["stop_after_first","detail","challenge","automatic"],n=n,code=sha(Path(__file__)),
                seconds=monotonic()-now,utc=utc()))
        print(stage,t,"sealed",n,"first hits",sum(~ix),"fruitful follow-ups",sum(ok[:,1]))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stages",nargs="+",choices=["pilot","policy","cal","paper"])
    ap.add_argument("--tasks",nargs="+",choices=list(SPEC),default=list(SPEC))
    a=ap.parse_args()
    reader=Reader()
    for stage in a.stages:
        for task in a.tasks:
            reader.run(stage,task)
