"""Compare action rewards on the same inner chronological split. No historical review feedback."""
from itertools import product
from time import monotonic
from pathlib import Path
import numpy as np
from delta_config import OUT,HOME,sha,read,publish,time_indices,utc
from decision_credit import learn,Credit,TYPES,MASKS
from delta_trial import Trial
from tune_delta import verify_tuning,TUNED
from select_base import ranking,summary
from effects import training
from scores import table

CREDIT=OUT/"utility.json"
OPTIONS={f"{m}/{r}/{w:g}":dict(policy=m,reader=r,strength=w)
         for m,r,w in product(("two_steps","adaptive"),TYPES,(.5,1.,1.5))}
OPTIONS.update({f"auto/{r}/{w:g}":dict(policy="two_steps",reader=r,strength=w,arm="auto")
                for r,w in product(TYPES,(.5,1.,1.5))})
MORE=("credit","credit_brier","credit_raw","credit_auto","credit_masked","credit_equal",
      "credit_same_first","credit_first","credit_rule","credit_auto_best","selected")
COMP=(("credit","base"),("credit","credit_auto"),("credit","credit_masked"),
      ("credit","credit_equal"),("credit","credit_same_first"),("credit","credit_first"),
      ("credit","credit_auto_best"),("credit","credit_brier"),("credit","credit_raw"),
      ("credit","agent"),("credit","serve"),("credit_rule","credit"),
      ("credit","timecap_9b"),("selected","base"),("selected","timecap_9b"))


def review():
    z=read(CREDIT)
    assert z["parent"]==sha(TUNED) and z["scores"]==sha(OUT/"utility_grid.csv")
    assert z["code"]==sha(Path(__file__)) and z["model"]==sha(HOME/"decision_credit.py")
    for t,fp in z["heads"].items():
        assert fp==sha(OUT/"policy/inner_credit"/(t+".json"))
    return z


def tune():
    if CREDIT.exists():
        return review()
    start=monotonic()
    v=verify_tuning()
    names=sorted(set(f["adjustment"] for f in v["release"].values()))
    rows=[]
    for t in v["eligible"]:
        learn(t,"learn")
        y=training(t,"policy")[time_indices(t,"check")]
        for name in names:
            trial=Trial(t,"policy",name)
            act=Credit(trial)
            p=np.stack([act.issue(**d)[0] for d in OPTIONS.values()])
            policy=trial.engine.decide(p)
            for tag,q,h in zip(OPTIONS,p,policy,strict=True):
                rows.append(dict(adjustment=name,task=t,n=len(y),arm=tag,**summary(y,q,h)))
    releases={}
    for tag,release in v["release"].items():
        subset=[r for r in rows if r["adjustment"]==release["adjustment"]]
        result={}
        for role in ("credit","auto"):
            ids=[x for x in OPTIONS if x.startswith("auto/")==(role=="auto")]
            best,_=ranking(subset,release["eligible"],ids)
            result[role]=dict(settings=OPTIONS[best["arm"]],training=best)
            print(tag,role,best,flush=True)
        pool={"serve":release["training"]["serve"],"credit":result["credit"]["training"],
              "credit_auto_best":result["auto"]["training"]}
        result["selected"]=max(pool,key=lambda i:(pool[i]["score"],pool[i]["f1"]))
        print("selected",result["selected"],flush=True)
        releases[tag]=result
    publish(CREDIT,dict(scores=table(OUT/"utility_grid.csv",rows),options=OPTIONS,release=releases,
          parent=sha(TUNED),code=sha(Path(__file__)),model=sha(HOME/"decision_credit.py"),
          heads={t:sha(OUT/"policy/inner_credit"/(t+".json")) for t in v["eligible"]},
          seconds=monotonic()-start,utc=utc()))
    return review()


def add(trial,z,release):
    a=Credit(trial)
    params=release["credit"]["settings"]
    modes=("active","brier","untrained","auto","masked","matched","same_first","first","rule")
    q=[a.issue(**params,arm=m) for m in modes]
    q.append(a.issue(**release["auto"]["settings"]))
    values=np.stack([p for p,_ in q])
    plans=np.stack([d for _,d in q])
    actions=trial.engine.decide(values)
    for k,new in (("arms",MORE[:-1]),("plans",MORE[:-1]),("p",values),
                  ("pred",actions),("columns",plans)):
        z[k]=np.concatenate([z[k],new])
    winner=release["selected"]
    for target,keys in (("p","arms"),("pred","arms"),("columns","plans")):
        j=list(z[keys]).index(winner)
        z[target]=np.concatenate([z[target],z[target][j:j+1]])
    for key in ("arms","plans"):
        z[key]=np.concatenate([z[key],["selected"]])
    return z


if __name__=="__main__":
    tune()
