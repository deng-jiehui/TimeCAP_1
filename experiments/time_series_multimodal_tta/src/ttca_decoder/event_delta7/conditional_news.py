"""Separate unexpected evidence from predictable coverage, with a common pre-event decoder state."""
from pathlib import Path
from time import monotonic
import numpy as np
from delta_config import HOME,OUT,SEEDS,read,sha,seal,checkpoint,matrix,time_indices,utc,publish
from delta_trial import Trial
from decision_credit import conservative_effect,coefficients,Credit
from response_model import Cases,combine
from replace_second import EXCHANGE,verify_exchange,settings
from choose_credit import review
from tune_delta import verify_tuning
from scores import table
from effects import training,update
from select_base import summary,ranking

CONDITION=OUT/"conditional.json"
BANK={"learn":"inner_norms","all":"final_norms"}
ROUTES=("active","auto","masked","first","untrained","matched","same_first","brier")
ARMS=("surprise","surprise_auto","surprise_masked","surprise_first","surprise_raw",
      "surprise_equal","surprise_same","surprise_brier","uncentered","uncentered_auto")
ONE_STEP=("agent","automatic","credit","credit_auto_best","credit_auto","credit_masked","replace","serve")
INSTANT=tuple("now_"+a for a in ONE_STEP)
PAIRS=tuple(("surprise",a) for a in ("base","surprise_auto","surprise_masked","surprise_first",
    "surprise_equal","surprise_same","surprise_raw","surprise_brier","uncentered","timecap_9b"))
PAIRS+=(("uncentered","uncentered_auto"),("surprise_auto","uncentered_auto"),("now_credit","base"),
        ("now_credit","now_credit_auto"),("now_credit","now_credit_masked"),
        ("credit","now_credit"),("now_agent","now_automatic"),("now_agent","base"),
        ("agent","now_agent"),("now_credit_auto_best","base"),("final","base"),("final","timecap_9b"))


def raw(c,cols,e):
    return combine(c.get(e,cols),cols>=0)


def learn(t,part):
    dest,done=checkpoint("policy",t,BANK[part])
    if done:
        assert read(dest.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    now=monotonic()
    c=Cases("policy",t,time_indices(t,part))
    e=conservative_effect(c,t)
    # Fit the ordinary reporting pattern, without labels, from historical *automatic* retrieval.
    # The label-dependent pilot reader was itself fitted on a separate earlier period.
    effect=np.stack([raw(c,c.pair(3),e),raw(c,c.pair(3,4),e)])
    seal(dest,"policy",t,dict(ids=c.ids,p=c.p,size=c.size,expected=effect,seeds=SEEDS),__file__,
         part=part,support=sha(OUT/"policy/impact"/(t+".json")),kernel=.045,prior_count=6.,
         seconds=monotonic()-now)


def ordinary(pre,model,s):
    h=model["p"][s]
    v=np.exp(-np.square(np.sqrt(pre[:,None])-np.sqrt(h[None])).sum(-1)/.045)
    means=[np.zeros_like(pre)]
    for dose in (1,2):
        weights=v*(model["size"]>=dose)[None]
        means.append(weights@model["expected"][dose-1]/(6.+weights.sum(axis=1,keepdims=True)))
    return np.stack(means)


def issue(trial):
    c=trial.c
    t=trial.task
    part="learn" if trial.stage=="policy" else "all"
    norms=matrix("policy",t,BANK[part])
    assert not set(c.ids).intersection(norms["ids"])
    v=verify_tuning()
    key=v["groups"][t]
    policy=review()["release"][key]["credit"]["settings"]["policy"]
    strength=settings(t)
    credit=Credit(trial)
    e=conservative_effect(c,t)
    reference=[ordinary(pre,norms,s) for s,pre in enumerate(c.p)]
    anchors=coefficients(trial.engine,trial.p)
    plans=[credit.issue(policy,"transfer",strength,mode)[1] for mode in ROUTES]
    plans.extend(plans[:2])
    post=[]
    for j,paths in enumerate(plans):
        a=[]
        for s,cols in enumerate(paths):
            tilt=raw(c,cols,e)
            if j<len(ROUTES):
                tilt-=reference[s][(cols>=0).sum(axis=1),c.i]
            a.append(update(trial.p[s],tilt*strength))
        post.append(np.stack(a))
    post=np.stack(post)
    act=(anchors[0]+anchors[1]*post).argmax(-1)
    for j in range(len(plans)):
        missing=(plans[j][:,:,0]<0)
        np.testing.assert_array_equal(post[j][missing],trial.p[missing])
    return post,act,np.stack(plans),anchors


def verify_condition():
    d=read(CONDITION)
    assert d["parent"]==sha(EXCHANGE) and d["code"]==sha(Path(__file__))
    assert d["grid"]==sha(OUT/"conditional_grid.csv")
    for t,fp in d["heads"].items():
        assert sha(OUT/"policy/inner_norms"/(t+".json"))==fp
    return d


def tune():
    if CONDITION.exists():
        return verify_condition()
    now=monotonic()
    v=verify_tuning()
    prior=verify_exchange()
    rows=[]
    for t in v["eligible"]:
        learn(t,"learn")
        tag=v["groups"][t]
        trial=Trial(t,"policy",v["release"][tag]["adjustment"])
        y=training(t,"policy")[time_indices(t,"check")]
        p,a,_,_=issue(trial)
        for j,arm in enumerate(ARMS):
            score=summary(y,p[j],a[j])
            rows.append(dict(task=t,arm=arm,**score))
            print(t,arm,round(score["f1"]*100,3),round(score["auroc"]*100,3))
    out={}
    for tag,entry in v["release"].items():
        parent=prior["release"][tag]
        opt=review()["release"][tag]
        prev=parent["selected"]
        baseline={"serve":entry["training"]["serve"],"credit":opt["credit"]["training"],
                  "credit_auto_best":opt["auto"]["training"],"replace":parent["train"]}[prev]
        main,options=ranking(rows,entry["eligible"],["surprise","surprise_auto"])
        chosen=main["arm"] if (main["score"],main["f1"])>(baseline["score"],baseline["f1"]) else prev
        out[tag]=dict(parent=prev,baseline=baseline,options=options,selected=chosen)
        print("locked family",tag,chosen)
    publish(CONDITION,dict(parent=sha(EXCHANGE),heads={t:sha(OUT/"policy/inner_norms"/(t+".json"))
                for t in v["eligible"]},code=sha(Path(__file__)),release=out,
                grid=table(OUT/"conditional_grid.csv",rows),seconds=monotonic()-now,utc=utc()))
    return verify_condition()


def add(trial,z,release):
    p,a,cols,(offset,slope)=issue(trial)
    idx=[list(z["arms"]).index(k) for k in ONE_STEP]
    pos=[list(z["plans"]).index(k) for k in ONE_STEP]
    q=z["p"][idx]
    fixed=(offset+slope*q).argmax(-1)
    for name,x in (("arms",ARMS+INSTANT),("plans",ARMS+INSTANT),
                   ("p",np.concatenate([p,q])),("pred",np.concatenate([a,fixed])),
                   ("columns",np.concatenate([cols,z["columns"][pos]]))):
        z[name]=np.concatenate([z[name],x])
    selected=release["selected"]
    for name,key in (("p","arms"),("pred","arms"),("columns","plans")):
        i=list(z[key]).index(selected)
        z[name]=np.concatenate([z[name],z[name][i:i+1]])
    for key in ("arms","plans"):
        z[key]=np.concatenate([z[key],["final"]])
    # No spillover even when there were earlier hits.
    base=z["pred"][list(z["arms"]).index("base")]
    for tag in ARMS+INSTANT:
        i=list(z["arms"]).index(tag)
        j=list(z["plans"]).index(tag)
        missing=z["columns"][j,:,:,0]<0
        np.testing.assert_array_equal(z["pred"][i][missing],base[missing])
    return z


if __name__=="__main__":
    tune()
