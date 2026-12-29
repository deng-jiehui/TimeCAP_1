"""Paired historical development assessment. No contact with the original endpoint."""
from argparse import ArgumentParser
from time import monotonic
from collections import defaultdict,Counter
from fcntl import flock,LOCK_EX,LOCK_NB
import os
import numpy as np
from free_config import OUT,TASKS,SPEC,FREEZE,SCORE,SEEDS,SEED,LOCK,read,sha,publish,utc
from archive_search import ARMS,PAIRS,PRIMARY
from forecast_free import freeze,checked,VARIANTS
from check_free import REPS,BLOCKS,untouched,verify_lock
from execute_free import check_task
from baseline import truth
from paired import draws,MEASURES
from scores import time_blocks,correct_test,table
from check_base import vote,stats
from study_config import CLOCK
from score_locked import bounds

MEAS=(*MEASURES,"brier")
D=SCORE.parent


def numeric(v):
    return float(v) if np.isfinite(v) else None


def estimates(z,y,weights):
    k=z["p"].shape[-1]
    n=len(y)
    p=z["p"].reshape(-1,len(SEEDS),n,k)
    pred=z["pred"].reshape(-1,len(SEEDS),n)
    measures=draws(y,pred,p,weights)
    calc=stats(y,pred.reshape(-1,n),p.reshape(-1,n,k))
    np.testing.assert_allclose(measures[0].reshape(-1,len(MEASURES))[:,:4],calc[:,:4],atol=1.e-9)
    if k==3 and len(set(y))==k:
        np.testing.assert_allclose(measures[0].reshape(-1,len(MEASURES))[:,4],calc[:,4],atol=1.e-9)
    loss=.5*((p-np.eye(k)[y])**2).sum(-1)
    brier=(weights@loss.reshape(-1,n).T).reshape(*measures.shape[:-1],1)/n
    panel=np.concatenate([measures,brier],axis=-1)
    correct=np.stack([vote(v,k)==y for v in pred])
    return panel.mean(2),panel[0].copy(),correct


def record(out,t,block,panel,individual,correct):
    n=correct.shape[1]
    for a,mode in enumerate(VARIANTS):
        first=a*len(ARMS)
        if block==BLOCKS[0]:
            for j,name in enumerate(ARMS):
                i=j+first
                entry=dict(task=t,n=n,variant=mode,arm=name)
                for m,key in enumerate(MEAS):
                    val=panel[:,i,m]
                    low,high,valid=bounds(val)
                    entry.update({key:numeric(val[0]),key+"_sd":numeric(individual[i,:,m].std(ddof=1)),
                                  key+"_lo":low,key+"_hi":high,key+"_valid":valid})
                out["metrics"].append(entry)
                for s,seed in enumerate(SEEDS):
                    out["seeds"].append(dict(task=t,n=n,variant=mode,arm=name,seed=seed,
                                        **dict(zip(MEAS,map(numeric,individual[i,s]),strict=True))))
        for left,right in PAIRS:
            i,j=first+ARMS.index(left),first+ARMS.index(right)
            delta=panel[:,i]-panel[:,j]
            test=correct_test(correct[i],correct[j])
            main=t=="equal7" and mode=="fixed" and block==BLOCKS[0] and (left,right) in PRIMARY
            family=len(PRIMARY) if main else len(PAIRS)*len(VARIANTS)
            item=dict(task=t,n=n,variant=mode,block=block,left=left,right=right,primary=main,**test,
                      mcnemar_adjusted=min(1.,test["mcnemar_p"]*family))
            for m,key in enumerate(MEAS):
                lo,hi,valid=bounds(delta[:,m])
                item.update({key:numeric(delta[0,m]),key+"_lo":lo,key+"_hi":hi,key+"_valid":valid})
            lo,hi,_=bounds(delta[:,0],family)
            item.update(f1_adjusted_lo=lo,f1_adjusted_hi=hi)
            out["paired"].append(item)


def audit(out,t,z,y):
    rows=[x for x in check_task(t)["rows"] if x["phase"]=="review"]
    assert [r["id"] for r in rows]==z["ids"].tolist()
    for v,mode in enumerate(VARIANTS):
        p=z["p"][v]
        actions=z["pred"][v]
        votes=np.stack([vote(a,p.shape[-1]) for a in actions])
        changed=(p!=p[0]).any(axis=(1,3))
        for i,name in enumerate(ARMS):
            docs=z["docs"][i]
            why=z["reason"][i]
            seen=docs>=0
            read=int(seen.sum())
            before=votes[0]==y
            after=votes[i]==y
            out["audit"].append(dict(task=t,n=len(y),variant=mode,arm=name,read=read,
                read_second=int(seen[:,1].sum()),no_read=int((~seen.any(1)).sum()),
                adopted=int((why=="admit").sum()),abstained=int((why=="no_evidence").sum()),
                tie=int((why=="tie").sum()),past_only=int((why=="past_only").sum()),
                redundant=int((why=="weaker_repeat").sum()),changed=int(changed[i].sum()),
                exact_fallback=int((~changed[i]).sum()),vote_changes=int((votes[i]!=votes[0]).sum()),
                mean_absolute_shift=float(abs(p[i]-p[0]).mean()),**correct_test(after,before)))
        for left,right in PAIRS:
            i,j=ARMS.index(left),ARMS.index(right)
            a,b=z["docs"][i],z["docs"][j]
            added=(a>=0)&(a[:,:,None]!=b[:,None,:]).all(-1)
            used=added&(z["reason"][i]=="admit")
            out["changes"].append(dict(task=t,variant=mode,left=left,right=right,n=len(y),
                 other_set=int((np.sort(a,axis=-1)!=np.sort(b,axis=-1)).any(-1).sum()),
                 new_documents=int(added.sum()),unique_used=int(used.sum()),
                 changed_probability=int((p[i]!=p[j]).any(axis=(0,2)).sum()),
                 changed_seed_votes=int((actions[i]!=actions[j]).sum()),
                 changed_votes=int((votes[i]!=votes[j]).sum()),**correct_test(votes[i]==y,votes[j]==y)))
        if mode=="fixed":
            for col,r in enumerate(rows):
                pred={name:int(votes[j,col]) for j,name in enumerate(ARMS)}
                out["matched"].append(dict(task=t,id=r["id"],date=str(z["dates"][col]),
                    assigned=len(ARMS),**pred,correct_base=int(pred["base"]==y[col]),
                    correct_agent=int(pred["agent"]==y[col]),correct_auto=int(pred["auto"]==y[col]),
                    correct_equal=int(pred["auto_equal"]==y[col])))
    for pos,r in enumerate(rows):
        p=z["p"][0]
        for j,name in enumerate(ARMS):
            for s,d in enumerate(z["docs"][j,pos]):
                if d<0:
                    continue
                kind="headline" if name=="headlines" else "full"
                item=r["readings"][f"{kind}:{d}"]
                out["articles"].append(dict(task=t,id=r["id"],arm=name,slot=s+1,index=int(d),doc=item["uid"],
                    visible=kind,offset=item["offset"],words=item["words"],total=item["total"],
                    choice=z["direction"][j,pos,s],reason=z["reason"][j,pos,s],gap=z["gap"][j,pos,s],
                    cap=z["magnitude"][j,pos,s],prior=p[0,:,pos].mean(0).tolist(),
                    posterior=p[j,:,pos].mean(0).tolist()))


def aggregate(out,bank,labels,reps):
    dates={t:z["dates"].tolist() for t,z in bank.items()}
    assert set(dates)==set(CLOCK)
    for block in BLOCKS:
        w=time_blocks(dates,CLOCK,block,reps)
        avg,seed,correct=[],[],[]
        for t,z in bank.items():
            x,s,c=estimates(z,labels[t],w[t])
            avg.append(x)
            seed.append(s)
            correct.append(c)
            record(out,t,block,x,s,c)
        record(out,"equal7",block,np.mean(avg,axis=0),np.mean(seed,axis=0),np.concatenate(correct,axis=1))
        print(utc(),"paired blocks",block,"complete",flush=True)
    assert len(out["metrics"])==8*len(ARMS)*len(VARIANTS)
    assert len(out["paired"])==8*len(PAIRS)*len(VARIANTS)*len(BLOCKS)


def verify_score():
    m=read(SCORE)
    assert m["freeze"]==sha(FREEZE) and m["n"]==382 and m["prior"]==untouched()
    for name,sig in m["files"].items():
        assert sha(D/name)==sig
    return m


def assess():
    if SCORE.exists():
        return verify_score()
    verify_lock()
    bank=checked()
    start=monotonic()
    out=defaultdict(list)
    labels={t:truth(t,"review") for t in TASKS}
    for t,z in bank.items():
        audit(out,t,z,labels[t])
    assert len(out["matched"])==382 and len({r["id"] for r in out["matched"]})==382
    aggregate(out,bank,labels,REPS)
    files={name+".csv":table(D/(name+".csv"),rows) for name,rows in out.items()}
    publish(SCORE,dict(files=files,freeze=sha(FREEZE),prior=untouched(),n=382,missing=0,
          prior_role="earlier training support, historical replay, not independent replication",
          endpoint_access=False,seeds=list(SEEDS),blocks=list(BLOCKS),reps=REPS,
          utc=utc(),seconds=monotonic()-start))
    for r in out["paired"]:
        if r["primary"]:
            print(r["left"],r["right"],r["f1"],r["f1_lo"],r["f1_hi"],flush=True)
    return verify_score()


def synthetic():
    # Exercise the whole metric path, including an absent class, without any task outcomes.
    rng=np.random.default_rng(SEED)
    bank={}
    labels={}
    for i,t in enumerate(TASKS):
        n=15+i
        k=len(SPEC[t]["classes"])
        p=rng.random((2,len(ARMS),len(SEEDS),n,k))
        p=p/p.sum(-1,keepdims=True)
        bank[t]=dict(p=p,pred=p.argmax(-1),dates=np.arange(n))
        labels[t]=np.zeros(n,dtype=int) if i==0 else np.arange(n)%k
    out=defaultdict(list)
    aggregate(out,bank,labels,80)
    assert all(r["auroc"] is None for r in out["metrics"] if r["task"]=="equal7")
    print("synthetic metric path verified")


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    p=ArgumentParser()
    p.add_argument("phase",choices=("freeze","score","check","synthetic"))
    a=p.parse_args()
    with (OUT/".assessment").open("a") as f:
        flock(f,LOCK_EX|LOCK_NB)
        if a.phase=="synthetic":
            synthetic()
        elif a.phase=="freeze":
            freeze()
        elif a.phase=="score":
            print(assess()["utc"])
        else:
            print(verify_score()["utc"])
