"""Forward reward diagnostic for the first update. Never called by a model or selector."""
from time import monotonic
import numpy as np
from check_base import vote,receipt
from study_config import RUN,SPEC,CLOCK,SEEDS,publish,sha,utc,read
from trajectories import load
from preference import decisions
from policy_eval import routes,Engine
from effects import training
from scores import time_blocks,matrices,correct_test,table

NAMES=("base","automatic","raw","blind","v1")


def extract(t):
    v=load("policy",t,"early_heads")
    state=load("policy",t,"states")
    a=load("policy",t)
    b=load("policy",t,"branches")
    start=len(a["ids"])-len(v["issued"])
    np.testing.assert_array_equal(a["ids"][start:],v["issued"])
    # The policy was updated exactly once before these trajectories were sealed.
    y=training(t,"policy")[start:]
    with receipt("policy",t) as z:
        assert z["reveal"][start-2]<z["times"][start]
        dates=z["dates"][start:]
    probs=np.concatenate([b["prob"],b["base"][:,None]],axis=1)[:,[0,1,2,3,4]]
    e,f=decisions(state,a,v,1.,blind=True)
    r,s=decisions(state,a,v,0.)
    choice=np.stack([np.full_like(r,4),np.full_like(r,3),routes(r,s),routes(e,f)],0)
    p0=probs[np.arange(len(a["ids"])),choice][:,:,start:]
    p=np.concatenate([p0,v["before"][None]],axis=0)
    np.testing.assert_array_equal(e[:,start:],v["entry"])
    pred=Engine(b["base"][:start][-64:],p[0]).decide(p)
    loss=.5*np.square(p-np.eye(p.shape[-1])[y]).sum(-1).mean(axis=1)
    ok=np.stack([vote(x,p.shape[-1])==y for x in pred])
    return dict(p=p,loss=loss,ok=ok,pred=pred,dates=dates,y=y,classes=p.shape[-1])


def summarize(data,block):
    weights=time_blocks({t:d["dates"].tolist() for t,d in data.items()},CLOCK,block,20000)
    estimates={}
    correct={}
    for t,d in data.items():
        w=weights[t]
        y=d["y"]
        x=matrices(y,d["pred"].reshape(-1,len(y)),d["classes"],w)
        x=x.reshape(len(w),len(NAMES),3,4).mean(2)
        b=w@d["loss"].T/len(y)
        estimates[t]=np.concatenate([x,b[:,:,None]],axis=-1)
        correct[t]=d["ok"]
    estimates["equal7"]=np.mean(list(estimates.values()),0)
    correct["equal7"]=np.concatenate(list(correct.values()),axis=1)
    rows=[]
    for t,v in estimates.items():
        for j,arm in enumerate(NAMES[:-1]):
            fix=correct_test(correct[t][-1],correct[t][j])
            row=dict(task=t,block=block,n=correct[t].shape[1],right=arm,**fix)
            for m,name in enumerate(("f1","kappa","ba","accuracy","brier_gain")):
                diff=v[:,-1,m]-v[:,j,m]
                if name=="brier_gain":
                    diff=-diff
                low,hi=np.quantile(diff[1:],[.025,.975])
                row.update({name:diff[0],name+"_lo":low,name+"_hi":hi,
                            name+"_v1":v[0,-1,m],name+"_reference":v[0,j,m]})
            rows.append(row)
    return rows


def main():
    start=monotonic()
    dest=RUN/"policy/forward"
    if (dest/"complete.json").exists():
        assert sha(dest/"paired.csv")==read(dest/"complete.json")["data"]
        return
    data={t:extract(t) for t in SPEC}
    n=sum(len(x["y"]) for x in data.values())
    assert n==510
    rows=[r for b in (8,4,16) for r in summarize(data,b)]
    fp=table(dest/"paired.csv",rows)
    publish(dest/"complete.json",dict(data=fp,n=n,parents={t:sha(RUN/"policy/early_heads"/(t+".json"))
       for t in SPEC},scope="training trajectory audit; not for selection",seconds=monotonic()-start,utc=utc()))
    for r in rows:
        if r["block"]==8 and r["task"]=="equal7":
            print(r["right"],r["n"],[round(float(r[m]),6) for m in ("f1","brier_gain","brier_gain_lo","brier_gain_hi")])


if __name__=="__main__":
    main()
