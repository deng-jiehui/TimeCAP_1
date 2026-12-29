"""Should the agent replace the default second result? A matched two-read decision.

Returns are observed at training time only. The replacement policy uses the difference
between the full and redacted first-result states, plus information visible either way.
Each extra search competes with keeping the automatic continuation at the same origin.
"""
from time import monotonic
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.linalg import solve
from delta_config import OUT,HOME,SEEDS,read,sha,seal,checkpoint,matrix,time_indices,utc,publish
from delta_trial import Trial,FOLDERS
from decision_credit import conservative_effect,coefficients
from response_model import Cases,posterior,gains,norm
from choose_credit import review,CREDIT
from tune_delta import verify_tuning
from batch_decision import Engine
from scores import table
from effects import training
from select_base import summary,ranking

EXCHANGE=OUT/"exchange.json"
BANK={"learn":"inner_exchange","all":"final_exchange"}
ARMS=("replace","same_lead","redact","raw_query","no_second","auto_then_agent",
       "auto_then_mask","reference_auto","unpenalized","with_program")
TESTS=(("replace","reference_auto"),("replace","same_lead"),("replace","redact"),
       ("replace","raw_query"),("replace","no_second"),("replace","unpenalized"),
       ("auto_then_agent","reference_auto"),("auto_then_agent","auto_then_mask"),
       ("replace","base"),("replace","timecap_9b"),("with_program","replace"))


def settings(t):
    y=verify_tuning()
    key=y["groups"][t]
    anchor=review()["release"][key]["auto"]["settings"]
    # Keep the calibrated reader from the strongest automatic replay. No new weight or threshold grid.
    assert anchor["reader"]=="transfer"
    return anchor["strength"]


def observable(c,p,blind=False):
    j=2 if blind else 1
    prior=p.max(axis=1,keepdims=True)
    age=c.age[:,0,None]
    vis=norm(c.h[j]-c.h[2])
    return np.column_stack([vis,norm(c.h[j]),softmax(c.q[j],axis=-1),p,prior,
                            np.exp(-age/24.),np.exp(-age/168.)])


def rewards(c,p,truth,e,alpha,off,slope):
    def score(j):
        return posterior(c,p,c.pair(0,j),e,alpha)
    standard=score(5)
    def decision(q):
        return softmax(512.*(off+slope*q),axis=1)
    u=(off+slope*truth)*64
    values=[]
    for j in (9,10,11):
        v=score(j)
        relative=gains(truth,standard,v)+np.sum(u*(decision(v)-decision(standard)),axis=1)
        assert np.allclose(relative[c.doc[:,j]==c.doc[:,5]],0.,atol=1.e-10)
        values.append(relative)
    return np.column_stack(values)


def learn(t,part):
    dest,done=checkpoint("policy",t,BANK[part])
    if done:
        assert read(dest.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    start=monotonic()
    strength=settings(t)
    m=matrix("policy",t,FOLDERS[part])
    c=Cases("policy",t,time_indices(t,part))
    np.testing.assert_array_equal(c.ids,m["ids"])
    truth=np.eye(c.k)[m["labels"]]
    warm=matrix("policy",t,"background")["warm"]
    off,slope=coefficients(Engine(warm,c.p),c.p)
    e=conservative_effect(c,t)
    ok=c.size>1
    result=[]
    for s,p in enumerate(c.p):
        f=observable(c,p)[ok]
        mu=f.mean(0) if len(f) else np.zeros(f.shape[1])
        x=norm(f-mu)
        x=np.column_stack([x,np.full(len(x),.3)])
        y=rewards(c,p,truth,e,strength,off[s],slope[s])[ok]
        # Store the training projection, with a day, not a document, as the unit of fitting.
        w=solve(x@x.T+4.*np.eye(len(x)),x,assume_a="pos") if len(x) else x
        result.append((mu,w,y))
    loc,w,value=map(np.stack,zip(*result))
    seal(dest,"policy",t,dict(ids=c.ids,seeds=SEEDS,loc=loc,w=w,reward=value),__file__,
         part=part,source=sha(CREDIT),strength=strength,actions=int(ok.sum()),ridge=4.,
         uncertainty="root sum of squared weighted observed gains, shrinkage heuristic only",
         seconds=monotonic()-start)


def decide(c,z,s,blind=False,conservative=True):
    """No second metadata or text. A zero projected gain always retains the default."""
    b=observable(c,c.p[s],blind)
    x=norm(b-z["loc"][s])
    weight=np.column_stack([x,np.full(c.n,.3)])@z["w"][s].T
    v=z["reward"][s]
    gain=weight@v
    if conservative:
        gain-=np.sqrt((weight*weight)@(v*v))
    a=np.column_stack([np.zeros(c.n),gain]).argmax(-1)
    return np.where(c.size>=2,np.array([5,9,10,11])[a],-1)


def columns(c,z,s):
    a=decide(c,z,s)
    blind=decide(c,z,s,True)
    def restricted(d):
        # D was chosen before reading anything. The first query and result are thus also identical
        # to automatic. On other origins, replay ordinary automatic retrieval without a switch.
        use=(c.first==3)
        assert np.all(c.doc[use,0]==c.doc[use,3])
        return c.pair(3,np.where(use,d,4))
    return dict(replace=c.pair(0,a),same_lead=c.pair(0,5),redact=c.pair(0,blind),
                raw_query=c.pair(0,1),no_second=c.pair(0),auto_then_agent=restricted(a),
                auto_then_mask=restricted(blind),reference_auto=c.pair(3,4),
                unpenalized=c.pair(0,decide(c,z,s,conservative=False)),with_program=c.pair(0,a))


def issue(trial):
    t=trial.task
    part="learn" if trial.stage=="policy" else "all"
    z=matrix("policy",t,BANK[part])
    c=trial.c
    assert not set(z["ids"]).intersection(c.ids)
    power=settings(t)
    e=conservative_effect(c,t)
    cols=[columns(c,z,s) for s in range(3)]
    paths=np.stack([np.stack([row[k] for row in cols]) for k in ARMS])
    p=np.empty((len(ARMS),*trial.p.shape))
    for j,arm in enumerate(ARMS):
        plan=paths[j]
        if arm!="no_second":
            np.testing.assert_array_equal(plan>=0,paths[0]>=0)
        for s in range(3):
            p[j,s]=posterior(c,trial.p[s],plan[s],e,power,c.rule if arm=="with_program" else 0)
    return p,trial.engine.decide(p),paths


def add(trial,z):
    p,act,cols=issue(trial)
    np.testing.assert_array_equal(z["p"][list(z["arms"]).index("credit_auto_best")],p[ARMS.index("reference_auto")])
    for k,a in (("arms",ARMS),("plans",ARMS),("p",p),("pred",act),("columns",cols)):
        z[k]=np.concatenate([z[k],a])
    return z


def verify_exchange():
    d=read(EXCHANGE)
    assert d["parent"]==sha(CREDIT) and d["code"]==sha(Path(__file__))
    assert d["grid"]==sha(OUT/"exchange_grid.csv")
    for t,fp in d["heads"].items():
        assert sha(OUT/"policy/inner_exchange"/(t+".json"))==fp
    return d


def tune():
    if EXCHANGE.exists():
        return verify_exchange()
    start=monotonic()
    cfg=verify_tuning()
    rows=[]
    for t in cfg["eligible"]:
        learn(t,"learn")
        tag=cfg["groups"][t]
        trial=Trial(t,"policy",cfg["release"][tag]["adjustment"])
        y=training(t,"policy")[time_indices(t,"check")]
        p,a,plans=issue(trial)
        for j,arm in enumerate(ARMS):
            r=summary(y,p[j],a[j])
            rows.append(dict(task=t,arm=arm,**r))
            print(t,arm,round(100*r["f1"],3),round(100*r["auroc"],3))
    releases={}
    for tag,entry in cfg["release"].items():
        prior=review()["release"][tag]
        parent=prior["selected"]
        prefix={"serve":entry["training"]["serve"],"credit":prior["credit"]["training"],
                "credit_auto_best":prior["auto"]["training"]}[parent]
        # Diagnostic ablations are deliberately ineligible. Add just the predeclared replacement policy.
        cur,_=ranking(rows,entry["eligible"],["replace"])
        chosen="replace" if (cur["score"],cur["f1"])>(prefix["score"],prefix["f1"]) else parent
        releases[tag]=dict(parent=parent,selected=chosen,train=cur)
    publish(EXCHANGE,dict(parent=sha(CREDIT),release=releases,utc=utc(),seconds=monotonic()-start,
        heads={t:sha(OUT/"policy/inner_exchange"/(t+".json")) for t in cfg["eligible"]},
        grid=table(OUT/"exchange_grid.csv",rows),code=sha(Path(__file__))))
    return verify_exchange()


if __name__=="__main__":
    tune()
