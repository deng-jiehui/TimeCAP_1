"""A marginal-value stopping policy. Predict which second search (if any) repays its cost."""
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax
from scipy.linalg import solve
from delta_config import OUT,HOME,SEEDS,sha,read,seal,checkpoint,matrix,utc,publish,time_indices
from delta_trial import Trial,FOLDERS
from decision_credit import coefficients,conservative_effect
from response_model import Cases,norm,gains
from effects import update,training
from choose_credit import review
from replace_second import settings
from conditional_news import CONDITION,verify_condition,ordinary,raw,BANK as EXPECTED
from tune_delta import verify_tuning
from scores import table
from batch_decision import Engine
from select_base import summary,ranking

POLICY=OUT/"budget.json"
BANK={"learn":"inner_stopping","all":"final_stopping"}
ARMS=("budget","budget_masked","budget_first","budget_equal","budget_continuation",
      "budget_autostop","budget_rules","budget_conservative","deployment")
COMPARE=tuple(("budget",b) for b in ("base","surprise_auto","budget_masked","budget_first",
        "budget_equal","budget_continuation","budget_autostop","budget_conservative","timecap_9b"))
COMPARE+=(("budget_rules","budget"),("deployment","base"),("deployment","timecap_9b"))


def ordinary_before(c,s,e):
    # Each query sees only earlier observations. Omit one additional origin for the reveal gap.
    p=c.p[s]
    v=np.exp(-np.square(np.sqrt(p[:,None])-np.sqrt(p[None])).sum(-1)/.045)
    v=np.tril(v,k=-2)
    q=[np.zeros_like(p)]
    for n,cols in ((1,c.pair(3)),(2,c.pair(3,4))):
        w=v*(c.size>=n)[None]
        q.append((w@raw(c,cols,e))/(6.+w.sum(axis=-1,keepdims=True)))
    return np.stack(q)


def correct(c,p,expected,e,plan,strength,rule=False):
    amount=(plan>=0).sum(1)
    u=raw(c,plan,e)-expected[amount,c.i]
    if rule:
        from impact import gate
        mask=gate(c.rule,c.get(c.e,plan),c.get(c.age,plan,np.inf),p)
        filtered=plan.copy()
        filtered[~mask]=-1
        u=raw(c,filtered,e)-expected[mask.sum(1),c.i]
    return update(p,strength*u)


def context(c,p,blind=False):
    # Redaction removes the entire first body and every quantity computed from that body.
    j=2 if blind else 1
    h=norm(c.h[j]-c.h[2])
    signal=np.zeros_like(p) if blind else c.e[:,0]
    meta=np.exp(-c.age[:,0,None]/24.)
    return np.column_stack([h,norm(c.h[j]),softmax(c.q[j],axis=1),signal,meta,p,p.max(-1)])


def fit_one(c,s,truth,e,strength,offset,slope):
    p=c.p[s]
    center=ordinary_before(c,s,e)
    before=correct(c,p,center,e,c.pair(0),strength)
    def decision(q):
        return softmax(512.*(offset+slope*q),axis=1)
    observed=64*(offset+slope*truth)
    values=[]
    for j in (5,9,10,11):
        after=correct(c,p,center,e,c.pair(0,j),strength)
        gain=(observed*(decision(after)-decision(before))).sum(-1)+gains(truth,before,after)
        values.append(gain)
    valid=c.size>1
    f=context(c,p)[valid]
    loc=f.mean(0) if len(f) else np.zeros(f.shape[1])
    x=np.column_stack([norm(f-loc),np.full(len(f),.3)])
    w=solve(x@x.T+4.*np.eye(len(x)),x,assume_a="pos") if len(x) else x
    return loc,w,np.stack(values,axis=1)[valid]


def learn(t,part):
    f,done=checkpoint("policy",t,BANK[part])
    if done:
        assert read(f.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    start=monotonic()
    c=Cases("policy",t,time_indices(t,part))
    m=matrix("policy",t,FOLDERS[part])
    np.testing.assert_array_equal(c.ids,m["ids"])
    truth=np.eye(c.k)[m["labels"]]
    e=conservative_effect(c,t)
    strength=settings(t)
    warm=matrix("policy",t,"background")["warm"]
    off,slope=coefficients(Engine(warm,c.p),c.p)
    results=[fit_one(c,s,truth,e,strength,off[s],slope[s]) for s in range(3)]
    loc,w,g=map(np.stack,zip(*results))
    seal(f,"policy",t,dict(ids=c.ids,seeds=SEEDS,loc=loc,w=w,g=g),__file__,strength=strength,
         parent=sha(CONDITION),part=part,ridge=4.,seconds=monotonic()-start)


def decide(c,s,m,blind=False,cautious=False,automatic=False):
    x=context(c,c.p[s],blind)
    w=np.column_stack([norm(x-m["loc"][s]),np.full(c.n,.3)])@m["w"][s].T
    v=m["g"][s]
    gain=w@v
    if cautious:
        gain-=np.sqrt((w*w)@(v*v))
    if automatic:
        gain=gain[:,:1]
    a=np.column_stack([np.zeros(c.n),gain]).argmax(-1)
    return np.where(c.size>1,np.array([-1,5,9,10,11])[a],-1)


def paths(c,s,m):
    a=decide(c,s,m)
    filled=np.where(a>=0,5,-1)
    return (c.pair(0,a),c.pair(0,decide(c,s,m,blind=True)),c.pair(0),c.pair(3,np.where(a>=0,4,-1)),
            c.pair(0,filled),c.pair(0,decide(c,s,m,automatic=True)),c.pair(0,a),
            c.pair(0,decide(c,s,m,cautious=True)))


def issue(trial):
    c=trial.c
    t=trial.task
    part="learn" if trial.stage=="policy" else "all"
    m=matrix("policy",t,BANK[part])
    expected=matrix("policy",t,EXPECTED[part])
    np.testing.assert_array_equal(m["ids"],expected["ids"])
    assert not set(c.ids).intersection(m["ids"])
    e=conservative_effect(c,t)
    strength=settings(t)
    anchors=coefficients(trial.engine,trial.p)
    plans=np.stack([np.stack(paths(c,s,m)) for s in range(3)],axis=1)
    for j in (3,4):
        np.testing.assert_array_equal(plans[j]>=0,plans[0]>=0)
    pred=[]
    for s in range(3):
        ref=ordinary(c.p[s],expected,s)
        pred.append(np.stack([correct(c,trial.p[s],ref,e,d,strength,j==6)
                                      for j,d in enumerate(plans[:,s])]))
    p=np.stack(pred,axis=1)
    h=(anchors[0]+anchors[1]*p).argmax(-1)
    return p,h,plans


def verify_budget():
    z=read(POLICY)
    assert z["parent"]==sha(CONDITION) and z["code"]==sha(Path(__file__))
    assert z["grid"]==sha(OUT/"budget_grid.csv")
    for t,fp in z["heads"].items():
        assert fp==sha(OUT/"policy/inner_stopping"/(t+".json"))
    return z


def tune():
    if POLICY.exists():
        return verify_budget()
    start=monotonic()
    v=verify_tuning()
    prereq=verify_condition()
    rows=[]
    for t in v["eligible"]:
        learn(t,"learn")
        tag=v["groups"][t]
        trial=Trial(t,"policy",v["release"][tag]["adjustment"])
        y=training(t,"policy")[time_indices(t,"check")]
        p,h,cols=issue(trial)
        for j,arm in enumerate(ARMS[:-1]):
            r=summary(y,p[j],h[j])
            n=float((cols[j]>=0).sum(-1).mean())
            rows.append(dict(task=t,arm=arm,reads=n,**r))
            print(t,arm,round(100*r["f1"],3),round(100*r["auroc"],3),round(n,3))
    releases={}
    for tag,z in v["release"].items():
        prev=prereq["release"][tag]
        key=prev["selected"]
        old=next((x for x in prev["options"] if x["arm"]==key),prev["baseline"])
        new,_=ranking(rows,z["eligible"],["budget"])
        winner="budget" if (new["score"],new["f1"])>(old["score"],old["f1"]) else key
        releases[tag]=dict(parent=key,selected=winner,train=new,reference=old)
        print("choice",tag,winner)
    publish(POLICY,dict(parent=sha(CONDITION),heads={t:sha(OUT/"policy/inner_stopping"/(t+".json"))
               for t in v["eligible"]},release=releases,seconds=monotonic()-start,utc=utc(),
               grid=table(OUT/"budget_grid.csv",rows),code=sha(Path(__file__))))
    return verify_budget()


def add(trial,z,release):
    p,a,cols=issue(trial)
    for name,x in (("arms",ARMS[:-1]),("plans",ARMS[:-1]),("p",p),("pred",a),("columns",cols)):
        z[name]=np.concatenate([z[name],x])
    selected=release["selected"]
    for name,key in (("p","arms"),("pred","arms"),("columns","plans")):
        i=list(z[key]).index(selected)
        z[name]=np.concatenate([z[name],z[name][i:i+1]])
    for key in ("arms","plans"):
        z[key]=np.concatenate([z[key],["deployment"]])
    return z


if __name__=="__main__":
    tune()
