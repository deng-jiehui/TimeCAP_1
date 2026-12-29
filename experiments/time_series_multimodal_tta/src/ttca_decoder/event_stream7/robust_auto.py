"""Extra negative controls and an in-training expected-benefit automatic retriever."""
from one_read import *
from skill_rank import predict

EXTRA=("past_level","past_joint","skip_level","skip_joint")
COMPARATORS=(*BASIC,*EXTRA)


def auxiliary(t,i,phase,scope,name):
    how="level" if name.endswith("_level") else "joint"
    method="skip" if name.startswith("skip_") else "value"
    return predict(t,i,phase,scope,how,method)


def inspect_controls(scope,where,methods):
    assert not LOCK.exists()
    folder=CAL/(where+"_"+scope)
    if (folder/"complete.json").exists():return
    s=monotonic()
    log,summary=[],[]
    for t in qualified():
        z=load(t)
        ix=rows(t,"cal")
        freq=prior(t,"cal")
        y=labels(t,"cal")
        base=z["p"][:,ix]
        plans={}
        for j in ix:
            i=int(j)
            result={}
            for name in methods:
                if name in EXTRA:
                    result[name]=auxiliary(t,i,"dev",scope,name)
                else:
                    q=query_for(t,i,name,"dev")
                    result[name]=ranked(t,i,q,scope)[:1]
            plans[i]=result
        scores=outcomes(t,"cal",plans,scope!="previous")
        for name in methods:
            summary.append(dict(task=t,method=name,n=len(ix),opens=sum(len(x[name]) for x in plans.values())))
            for axis in READS:
                delta=change(base,plans,scores,name,axis)
                for beta in SCALES:
                    p=apply(base,delta,beta,LOSS_CAP)
                    for balance in PENALTY:
                        pred=classify(z,p,ix,freq,balance)
                        ref=classify(z,base,ix,freq,balance)
                        cfg=f"{axis}/{beta:g}/{balance:g}"
                        log.append(line(t,name,cfg,y,p,pred,ref))
    table(folder/"routes.csv",summary)
    table(folder/"per_task.csv",log)
    table(folder/"mean.csv",aggregate(log))
    publish(folder/"complete.json",dict(tasks=qualified(),code=sha(Path(__file__)),scope=scope,
        methods=methods,seconds=monotonic()-s,utc=utc(),tables={p.name:sha(p) for p in folder.glob("*.csv")}))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("scope",choices=("previous","fresh"))
    p.add_argument("kind",choices=("cold","extra"))
    a=p.parse_args()
    inspect_controls(a.scope,a.kind,EXTRA if a.kind=="extra" else ("cold",))
