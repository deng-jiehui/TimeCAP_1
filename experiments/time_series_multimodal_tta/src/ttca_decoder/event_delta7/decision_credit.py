"""Counterfactual action learning on the scale of the rolling Macro-F1 decision.

Scores and slopes come from the actual decoder at the *same* pre-event state.
Only the current training label is substituted. No action has access to its
own returned document until after the retrieval decision.
"""
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax
from delta_config import HOME,OUT,HISTORY,SEEDS,digest,sha,read,matrix,time_indices,seal,checkpoint
from effects import training,update,centered
from batch_decision import Engine
from response_model import Cases,head,evaluate,posterior,gains
from delta_trial import FOLDERS

TYPES=("literal","transfer","joint")
MASKS={"learn":"inner_credit","all":"final_credit"}
PARAMS=dict(temperature=.125,credit="expected F1 with current outcome revealed + paired Brier gain",
            first_prior=.20,follow_prior=.25,pilot_clip=1.,ridge=4.)


def coefficients(engine,pre):
    """For every current class probability q, the decoder compares offset + slope * q."""
    prev=engine.decide(pre[None])[0]
    h=engine.h
    warm=engine.warm[-h:].argmax(-1)
    offset=np.zeros_like(pre)
    slope=np.zeros_like(pre)
    for s,(f,b) in enumerate(engine.mx):
        prior=np.r_[np.full(h-len(warm),-1),warm,prev[s]]
        hist=np.lib.stride_tricks.sliding_window_view(prior,h)[:-1]
        for j in range(pre.shape[-1]):
            m=hist==j
            count=m.sum(1)
            row=np.arange(len(m))
            offset[s,:,j]=(m*b[row,j,count]).sum(-1)
            slope[s,:,j]=f[row,j,count]+(m*b[row,j,count+1]).sum(-1)-offset[s,:,j]
    np.testing.assert_array_equal((offset+slope*pre).argmax(-1),prev)
    return offset,slope


def transfer(c,t):
    # Early reader trained on 1,906 earlier origins only. Undo the feature scaling used by
    # the residual model so that the archived pilot regression sees its exact feature convention.
    path=HISTORY/"pilot/reader"/(t+".npz")
    assert sha(path)==read(path.with_suffix(".json"))["data"]
    x=c.x.copy()
    x[...,-2:]*=4.
    with np.load(path,allow_pickle=False) as z:
        score=(x-z["loc"])@z["coef"]/z["rate"]
    score[c.doc<0]=0.
    return centered(np.clip(score,-1.,1.))


def conservative_effect(c,t):
    # The pilot gives indirect context to evidence that need not explicitly name the outcome.
    return (c.e+transfer(c,t))*.5


def train_one(c,p,y,offset,slope,effect,decision=True):
    observed=np.eye(c.k)[y]
    realized=(offset+slope*observed)*64
    def soft(q):
        return softmax((offset+slope*q)*(64/PARAMS["temperature"]),axis=-1)
    def advantage(after,before):
        diff=(realized*(soft(after)-soft(before))).sum(-1)
        return gains(observed,before,after)+decision*diff
    def response(a,b=-1):
        return posterior(c,p,c.pair(a,b),effect,1.)
    first=response(0)
    proposed=response(0,np.where(c.code>0,1,-1))
    # The first decision can retain the 9B two-step plan or commit to a targeted single search.
    # For initial action preference, compare to the original two-step plan, not to a zero read.
    lead=np.stack([advantage(response(j),proposed) for j in (6,7,8)],axis=1)
    probe=np.stack([advantage(response(0,j),first) for j in (9,10,11)],axis=1)
    a=head(c.h[0],c.q[0],p,c.size>0,lead)
    b=head(c.h[1],c.q[1],p,c.size>1,probe)
    return dict(lead_center=a[0],lead_w=a[1],probe_center=b[0],probe_w=b[1])


def learn(t,part):
    dest,done=checkpoint("policy",t,MASKS[part])
    if done:
        assert read(dest.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    start=monotonic()
    ix=time_indices(t,part)
    c=Cases("policy",t,ix)
    m=matrix("policy",t,FOLDERS[part])
    np.testing.assert_array_equal(m["ids"],c.ids)
    y=m["labels"]
    warm=matrix("policy",t,"background")["warm"]
    eng=Engine(warm,c.p)
    offset,slope=coefficients(eng,c.p)
    effects=conservative_effect(c,t)
    fields={}
    for condition,use in (("utility",True),("brier",False)):
        r=[train_one(c,p,y,offset[s],slope[s],effects,use) for s,p in enumerate(c.p)]
        for k in r[0]:
            fields[condition+"_"+k]=np.stack([a[k] for a in r])
    assert all(np.isfinite(a).all() for a in fields.values())
    seal(dest,"policy",t,dict(ids=c.ids,seeds=SEEDS,**fields),__file__,part=part,params=PARAMS,
         pilot=sha(HISTORY/"pilot/reader"/(t+".json")),parent=sha(OUT/"policy"/FOLDERS[part]/(t+".json")),
         seconds=monotonic()-start)


def path(c,p,model,s,policy="two_steps",masked=False,objective="utility",use_learning=True):
    """Return only column IDs. Other result bodies, timings and labels are inaccessible to the policy."""
    def coeff(k):
        return model[objective+"_"+k][s]
    lead=np.zeros(c.n,int)
    if use_learning and policy=="adaptive":
        adv=evaluate(c.h[0],c.q[0],p,coeff("lead_center"),coeff("lead_w"))
        lead=np.column_stack([np.full(c.n,PARAMS["first_prior"]),adv]).argmax(-1)
    first=np.array([0,6,7,8])[lead]
    j=2 if masked else 1
    logits=c.q[j]
    scores=softmax(logits,axis=1)*PARAMS["follow_prior"]
    if use_learning:
        scores[:,1:]+=evaluate(c.h[j],logits,p,coeff("probe_center"),coeff("probe_w"))
    a=scores.argmax(-1)
    return c.pair(first,np.where((c.size>=2)&(lead==0)&(a>0),8+a,-1))


class Credit:
    def __init__(self,trial):
        self.trial=trial
        c=trial.c
        part="learn" if trial.stage=="policy" else "all"
        m=matrix("policy",trial.task,MASKS[part])
        assert not set(m["ids"]).intersection(c.ids)
        self.actions={}
        for policy in ("two_steps","adaptive"):
            for mode in ("active","masked","brier","untrained"):
                self.actions[policy,mode]=np.stack([path(c,p,m,s,policy,mode=="masked",
                            "brier" if mode=="brier" else "utility",mode!="untrained") for s,p in enumerate(c.p)])
        self.readings={}
        shared=conservative_effect(c,trial.task)
        for s in range(3):
            self.readings["literal",s]=c.e
            self.readings["transfer",s]=shared
            self.readings["joint",s]=.5*(shared+trial.effects["residual",s])

    def issue(self,policy,reader,strength,arm="active"):
        trial=self.trial
        c=trial.c
        a=self.actions[policy,"active"]
        if arm in ("active","masked","brier","untrained"):
            cols=self.actions[policy,arm]
        elif arm=="auto":
            cols=np.stack([c.pair(3,4)]*3)
        elif arm=="matched":
            cols=np.stack([c.pair(3,np.where(row[:,1]>=0,4,-1)) for row in a])
        elif arm=="same_first":
            cols=np.stack([c.pair(row[:,0],np.where(row[:,1]>=0,5,-1)) for row in a])
        elif arm=="first":
            cols=np.stack([c.pair(row[:,0]) for row in a])
        elif arm=="rule":
            cols=a
        else:
            raise ValueError(arm)
        if arm in ("matched","same_first"):
            np.testing.assert_array_equal(a>=0,cols>=0)
        if arm in ("masked","first","same_first"):
            np.testing.assert_array_equal(cols[:,:,0],a[:,:,0])
        v=np.stack([posterior(c,trial.p[s],col,self.readings[reader,s],strength,
                         c.rule if arm=="rule" else 0) for s,col in enumerate(cols)])
        return v,cols
