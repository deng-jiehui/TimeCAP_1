"""Single training-period review after *both* prediction seals.

This module has no endpoint scoring mode. Author IDs are checked with the unlabelled
manifest. The outcome loader is restricted to train_y before the 80% boundary.
"""
from collections import defaultdict
from time import monotonic
from pathlib import Path
import numpy as np
from delta_config import OUT,HOME,LOCK,SEEDS,WINDOWS,TASKS,PRE,sha,read,publish,digest,utc,matrix
from issue_delta import finalize,frozen
from lock_delta import PAIRS,METHODS,verify
from delta_trial import PRIMARY
from timecap_votes import ARMS as REFERENCES
from audit_fit import prefix
from scores import table,correct_test
from score_locked import panels,bounds
from paired import MEASURES
from prediction_bounds import bound

ALL=METHODS+REFERENCES
REPORT=OUT/"assessment"
COMPLETE=REPORT/"complete.json"
INIT=REPORT/"scope.json"


def train_labels(t,z):
    src=WINDOWS/"encoder"/(t+".npz")
    meta=read(WINDOWS/"preflight.json")["tasks"][t]
    assert sha(src)==meta["sha256"]
    stop=4*int(meta["n_train"])//5
    start=int(PRE[t]["fit"])+1
    assert stop-start==int(PRE[t]["n"])==len(z["ids"])
    np.testing.assert_array_equal(prefix(src,"ids",stop).ravel()[start:],z["ids"])
    return prefix(src,"train_y",stop).ravel()[start:].astype(int)


def results(z,store,block):
    task=z.task
    if block==8:
        for i,arm in enumerate(ALL):
            r=dict(task=task,n=z.n,arm=arm)
            for k,key in enumerate(MEASURES):
                x=z.draws[:,i,k]
                low,high,n=bounds(x)
                r.update({key:float(x[0]),key+"_sd":float(z.estimates[i,:,k].std(ddof=1)),
                         key+"_lo":low,key+"_hi":high,key+"_valid":n})
            store["metrics"].append(r)
            for j,seed in enumerate(SEEDS):
                store["seeds"].append(dict(task=task,n=z.n,arm=arm,seed=seed,
                                    **dict(zip(MEASURES,z.estimates[i,j],strict=True))))
    for left,right in PAIRS:
        i,j=ALL.index(left),ALL.index(right)
        p=correct_test(z.right[i],z.right[j])
        primary=(left,right) in PRIMARY and task=="equal7" and block==8
        family=len(PRIMARY) if primary else len(PAIRS)
        r=dict(task=task,n=z.n,left=left,right=right,block=block,primary=primary,**p,
               mcnemar_adjusted=min(1.,family*p["mcnemar_p"]))
        v=z.draws[:,i]-z.draws[:,j]
        for k,key in enumerate(MEASURES):
            a,b,n=bounds(v[:,k])
            r.update({key:float(v[0,k]),key+"_lo":a,key+"_hi":b,key+"_valid":n})
        lo,hi,_=bounds(v[:,0],family)
        r.update(f1_adj_lo=lo,f1_adj_hi=hi)
        store["paired"].append(r)


def documents(z,q,name):
    cols=z["columns"][list(z["plans"]).index(name)]
    v=q["slots"][np.arange(q["count"].size)[None,:,None],cols]
    return np.where(cols>=0,v,-1)


def diagnostics(stage,bank):
    data=[]
    changes=[]
    dates=[]
    for t,z in bank.items():
        q=matrix(stage,t,"controlled")
        pos=list(z["arms"])
        base=pos.index("base")
        n=len(z["ids"])
        dates.append(dict(task=t,n=n,first=str(z["dates"][0]),last=str(z["dates"][-1]),
                     common_cutoffs=int(np.sum(np.diff(z["times"])==0)),eligible=int(np.sum(q["count"]>0)),
                     pairs=int(np.sum(q["count"]>=2)),no_result=int(np.sum(q["count"]==0))))
        for arm in z["plans"]:
            h=documents(z,q,arm)
            j=pos.index(arm)
            altered=(z["pred"][j]!=z["pred"][base])
            post=(np.abs(z["p"][base]-z["p"][j]).max(-1)>1.e-10)
            n1=np.sum(h[...,0]>=0)/3
            n2=np.sum(h[...,1]>=0)/3
            data.append(dict(task=t,n=n,arm=arm,first=n1,second=n2,mean_reads=(n1+n2)/n,
                empty=int(np.sum(q["count"]==0)),unread=n-n1,format_error=0,
                malformed_rule=int(not read(OUT/"policy/rules"/(t+".json"))["valid"]),
                missing_prediction=0,posterior_changes=post.sum()/3,changed=altered.sum()/3,
                changed_without_new_probability=(altered&~post).sum()/3,
                changed_without_current_read=(altered&(h[...,0]<0)).sum()/3))
        for left,right in PAIRS:
            if right not in pos or left not in pos:
                continue
            i,j=pos.index(left),pos.index(right)
            r=bound(z["pred"][i],z["pred"][j],z["p"].shape[-1])
            docchange=leadchange=secondchange=None
            if left in z["plans"] and right in z["plans"]:
                a=documents(z,q,left)
                b=documents(z,q,right)
                leadchange=(a[...,0]!=b[...,0]).sum()/3
                secondchange=(a[...,1]!=b[...,1]).sum()/3
                docchange=(a!=b).any(-1).sum()/3
            changes.append(dict(task=t,n=n,left=left,right=right,first_different=leadchange,
                  second_different=secondchange,documents_different=docchange,**r))
    return {stage+"_actions":data,stage+"_changes":changes,stage+"_coverage":dates}


def verify_score():
    z=read(COMPLETE)
    assert z["scope"]==sha(INIT)
    for k,v in z["tables"].items():
        assert sha(REPORT/k)==v
    return z


def main():
    if COMPLETE.exists():
        print("Verified existing results",verify_score()["utc"])
        return
    start=monotonic()
    cfg=verify()
    paper=finalize("paper")
    cal=finalize("cal")
    assert all(tuple(v["arms"])==ALL for v in cal.values())
    assert sum(len(v["ids"]) for v in cal.values())==1067
    assert sum(len(v["ids"]) for v in paper.values())==1782
    assert all(set(cal[t]["ids"]).isdisjoint(paper[t]["ids"]) for t in TASKS)
    ref={s:sha(frozen(s)) for s in ("paper","cal")}
    scope=dict(seals=ref,lock=sha(LOCK),assessment=sha(Path(__file__)),outcomes="train_y[fit+1:4*n_train//5]",
               blocks=cfg["blocks"],reps=cfg["draws"],pairs=PAIRS)
    publish(INIT,scope)
    records=defaultdict(list)
    for s,b in (("paper",paper),("cal",cal)):
        records.update(diagnostics(s,b))
    # This is the sole point at which the historical calibration outcomes become accessible.
    labels={t:train_labels(t,cal[t]) for t in TASKS}
    for block in cfg["blocks"]:
        for panel in panels(cal,labels,block,cfg["draws"]):
            results(panel,records,block)
            print(utc(),"training review",block,panel.task,panel.n,flush=True)
        del panel
    assert len(records["metrics"])==8*len(ALL)
    assert len(records["paired"])==8*len(PAIRS)*len(cfg["blocks"])
    assert len(records["seeds"])==8*len(ALL)*3
    checks={name+".csv":table(REPORT/(name+".csv"),rows) for name,rows in records.items()}
    publish(COMPLETE,dict(scope=sha(INIT),tables=checks,utc=utc(),seconds=monotonic()-start,
           n=1067,blind=1782,endpoint_scores=0,methods=len(ALL),seeds=SEEDS))
    print("Historical training results only",verify_score()["utc"],flush=True)


if __name__=="__main__":
    main()
