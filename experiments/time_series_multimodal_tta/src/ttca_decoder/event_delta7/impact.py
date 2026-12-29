"""Identical evidence reading for every method, with an early training-only reflection."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import re
import numpy as np
from scipy.special import softmax
from inference import Model
from observations import Hidden,citation
from effects import training,update
from delta_config import (OUT,PLAN,HISTORY,SPEC,STAGES,TASKS,LOCK,checkpoint,seal,read,sha,
                          matrix,time_indices,check,digest,utc,publish)

RULES=("accept all informative evidence","accept only reports no older than one day",
       "require a clear directional effect", "require two reports with matching directions",
       "accept only an explicit challenge to the prior","make no correction")


def prompt(t,d,cut):
    names=SPEC[t]["classes"]
    sense=("C Extreme outcomes become more plausible than the middle." if len(names)>2 else
           "C The report is relevant but the direction is ambiguous.")
    return (SPEC[t]["question"]+"\nPublic information: "+citation(d,cut)+"\n"+d["text"]+
            "\nHow should this report change the odds compared with NOT observing it? "
            "Consider credible indirect effects on the target and time window too. Do not treat silence as "
            "negative evidence. Cancellations, wrong location or stale evidence need not change the odds."
            "\nA Shift toward "+names[0]+".\nB Shift toward "+names[-1]+".\n"+sense+
            "\nD No useful link to the target at this horizon.\nAnswer with one letter.")


def signal(logits,age,k):
    """A finite log-odds adjustment. No document and ambiguous binary evidence have zero direct effect."""
    w=softmax(logits.astype(float),axis=-1)
    u=np.linspace(-1.,1.,k)
    shape=u*u-np.mean(u*u)
    effect=(w[...,1]-w[...,0])[...,None]*u+w[...,2,None]*shape
    return effect*np.exp(-age[...,None]/48.)*.5


def gate(rule,e,age,p):
    direction=e[...,-1]-e[...,0]
    ok=np.isfinite(age)
    if rule==0:
        return ok
    if rule==1:
        return ok & (age<=24)
    if rule==2:
        return ok & (abs(direction)>.25)
    if rule==3:
        return ok & ((np.min(direction,axis=1)*np.max(direction,axis=1)>0) &
                     np.all(ok,axis=1))[:,None]
    if rule==4:
        return ok & ((direction*(p[:,-1]-p[:,0])[:,None])<0)
    assert rule==5
    return np.zeros_like(ok)


def combine(e,m):
    return np.sum(e*m[...,None],axis=1)/np.sqrt(np.maximum(1,m.sum(axis=1)))[:,None]


def read_docs(stage,t,docs,encoder):
    path,done=checkpoint(stage,t,"impact")
    if done:
        assert read(path.with_suffix(".json"))["code"]==sha(Path(__file__))
        return
    start=monotonic()
    z=matrix(stage,t,"controlled")
    live=z["slots"]>=0
    age=np.full(live.shape,np.inf,dtype=float)
    items=[]
    for i,j in zip(*np.nonzero(live)):
        d=docs[z["slots"][i,j]]
        age[i,j]=(int(z["times"][i])-d["ts"])/3600.
        assert 0<age[i,j]<=336 and len(d["text"].split())<=148
        items.append(prompt(t,d,z["times"][i]))
    _,log,meta=encoder.encode(f"{stage}/{t}/impact",items,False)
    scores=np.zeros((*live.shape,4),np.float32)
    scores[live]=log
    data=dict(ids=z["ids"],times=z["times"],slots=z["slots"],age=age,logits=scores)
    seal(path,stage,t,data,__file__,source=sha(OUT/stage/"controlled"/(t+".json")),info=meta,
         hardware=encoder.model.device,setup=sha(PLAN),seconds=monotonic()-start)
    print(utc(),stage,t,"impact",meta["distinct"],"votes",np.bincount(log.argmax(-1),minlength=4),flush=True)


def reflect(t,model):
    """A constrained rule plus a short natural-language hypothesis. No holdout labels."""
    path=OUT/"policy/rules"/(t+".json")
    if path.exists():
        assert read(path)["code"]==sha(Path(__file__))
        return
    start=monotonic()
    z=matrix("policy",t,"impact")
    bg=matrix("policy",t,"background")
    np.testing.assert_array_equal(z["ids"],bg["ids"])
    ix=time_indices(t,"learn")
    y=training(t,"policy")[ix]
    p=bg["p"][0].mean(0)[ix]
    truth=np.eye(p.shape[-1])[y]
    age=z["age"][ix,:2]
    e=signal(z["logits"][ix,:2],age,p.shape[-1])
    report=[]
    for i,meaning in enumerate(RULES):
        mask=gate(i,e,age,p)
        q=update(p,combine(e,mask))
        reward=.5*((p-truth)**2-(q-truth)**2).sum(-1)
        report.append(dict(rule=i,meaning=meaning,n=len(p),active=int(mask.any(-1).sum()),
                 better=int((reward>1.e-7).sum()),worse=int((reward< -1.e-7).sum()),
                 gain=float(reward.mean())))
    data="\n".join("R{rule} {meaning}. Active {active}, helped {better}, hurt {worse}, "
           "mean gain {gain:+.6f}".format(**r) for r in report)
    query=(SPEC[t]["question"]+"\nLearn a rule from your own search history. For "+str(len(p))+
           " completed forecasts, compare each option to keeping the same prior. Positive mean Brier "
           "gain is good. The mean includes all misses. Avoid relying on tiny counts or negative gains.\n"+
           data+"\nPick one R0 through R5 to apply in the next period. Derive a short rule grounded "
           "in these figures. Begin with its code, then IF ... THEN ...")
    key,text=model.run(t+" reflection",[(query,0)])[0]
    m=re.match(r"^\s*R([0-5])\b",text,flags=re.I)
    rule=int(m[1]) if m else 5
    publish(path,dict(task=t,source=sha(OUT/"policy/impact"/(t+".json")),n=len(y),ids=digest(z["ids"][ix].tolist()),
           query=key,statistics=report,generated=text,valid=m is not None,rule=rule,meaning=RULES[rule],
           seconds=monotonic()-start,code=sha(Path(__file__)),utc=utc(),hardware=model.device))
    print(utc(),t,"hypothesis",rule,text,flush=True)


def main(args):
    check()
    todo=[(s,t) for s in args.stages for t in args.tasks if not checkpoint(s,t,"impact")[1]
          or (s=="policy" and not (OUT/"policy/rules"/(t+".json")).exists())]
    if not todo:
        print("complete")
        return
    if any(s=="paper" for s,_ in todo):
        assert read(LOCK)["code"]["impact.py"]==sha(Path(__file__))
    src=HISTORY/"index/docs.json"
    assert sha(src)==read(src.with_name("complete.json"))["files"][src.name]
    docs=read(src)
    cache=OUT/"impact_cache"
    cache.mkdir(parents=True,exist_ok=True)
    model=Model(OUT/f"impact_{args.physical}.sqlite",args.physical)
    try:
        encoder=Hidden(model,cache)
        for s,t in todo:
            read_docs(s,t,docs,encoder)
            if s=="policy":
                reflect(t,model)
    finally:
        model.close()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stages",choices=STAGES,nargs="+")
    p.add_argument("--physical",required=True,type=int,choices=(0,1))
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    main(p.parse_args())
