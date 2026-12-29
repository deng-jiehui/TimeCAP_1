"""One descriptive run on already used internal calibration. No target/test/review function."""
from facts_plan import *
from scores import correct_test,time_blocks
from study_config import CLOCK as PERIODS
from requests9 import requests as previous_queries
from unittest.mock import patch
import evaluate_free as ev

D=COMPLETE.parent
VIEWS=("free","ground","clock","valid","agent","same_strong","adaptive","machine","strong","auto")


def aggregate(out,groups,y,reps):
    calendars={t:v["dates"].tolist() for t,v in groups.items()}
    with patch.multiple(ev,ARMS=ARMS,PAIRS=COMPARE,PRIMARY=MAIN,VARIANTS=("fixed",)):
        for block in BLOCKS:
            weights=time_blocks(calendars,PERIODS,block,reps)
            pieces={}
            for t,z in groups.items():
                pieces[t]=ev.estimates(z,y[t],weights[t])
                ev.record(out,t,block,*pieces[t])
            for title,scope in (("equal7",TASKS),("screened",SCOPE)):
                a,b,c=zip(*(pieces[t] for t in scope),strict=True)
                ev.record(out,title,block,np.mean(a,axis=0),np.mean(b,axis=0),np.concatenate(c,axis=1))
            print(utc(),"block",block,"completed",flush=True)
    assert sum(int(r["primary"]) for r in out["paired"])==len(MAIN)
    assert len(out["metrics"])==len(ARMS)*(len(TASKS)+2)
    assert len(out["paired"])==len(COMPARE)*(len(TASKS)+2)*len(BLOCKS)


def query_stats(out,t,phase):
    visible=view(t)
    for i in points(t,phase):
        k=clocked(t,phase,i)
        record=all_data(t,phase)
        row=dict(task=t,phase=phase,id=visible["ids"][i],cut=int(visible["times"][i]),
                 options=len(listing(t,i)),older=len(listing(t,i,False)))
        for name,r,mode in (("free",previous_queries(t,phase)[i],"initial"),
                            ("ground",plans(t,phase)[i],"responds"),
                            ("clock",queries(t,phase)[i],"timed")):
            q=r["query"]
            key=k[name]
            info=markers(q,visible["times"][i])
            row[name+"_query"]=q
            row[name+"_status"]=r["status"]
            row[name+"_conflict"]=int(impossible(q))
            row[name+"_suspect"]=info["possible_future_observation"]
            row[name+"_needs"]=int(wants_interval(q))
            row[name+"_aligned"]=int(bool(key and overlap(t,i,key)))
            row[name+"_source"]=doc(key)["source"] if key else ""
            row[name+"_answered"]=int(bool(key and record[i,mode,key].argmax()==0))
        row["retained"]=int(k["clock"]==k["valid"] and bool(k["clock"]))
        row["another"]=int(bool(k["valid"]) and k["clock"]!=k["valid"])
        row["removed"]=int(bool(k["clock"]) and not k["valid"])
        row["valid_answer"]=int(bool(k["valid"]) and record[i,"timed",k["valid"]].argmax()==0)
        out["queries"].append(row)


def detail(out,t,z,truth):
    v=view(t)
    p,docs,pred,verdict=z["p"],z["docs"],z["pred"],z["verdict"]
    ix=points(t,"cal")
    n=len(ix)
    votes=np.stack([vote(row,p.shape[-1]) for row in pred])
    for a,name in enumerate(ARMS):
        default=ARMS.index("regular_balanced" if name.endswith("_balanced") else "regular")
        baseline=votes[default]
        read=docs[a]!=""
        accepted=verdict[a]=="accepted"
        changed=(p[a]!=p[0]).any(axis=(0,2))
        assert (changed<=accepted).all() and (accepted<=read).all()
        extra=[bool(s) and doc(s)["source"] in ADDED for s in docs[a]]
        texts=[bool(s) and readable(doc(s)) for s in docs[a]]
        out["audit"].append(dict(task=t,arm=name,n=n,missing=0,read=int(read.sum()),prose=sum(texts),
            new_documents=sum(extra),no_read=int((~read).sum()),passage_ok=int(accepted.sum()),
            rejected=int((read&~accepted).sum()),read_no_change=int((read&~changed).sum()),
            unsupported=int((verdict[a]=="unsupported").sum()),wrong=int((verdict[a]=="outside").sum()),
            impossible=int((verdict[a]=="impossible").sum()),no_overlap=int((verdict[a]=="no_overlap").sum()),
            change=int(changed.sum()),exact_fallback=int((~changed).sum()),
            seed_changes=int((pred[a]!=pred[default]).sum()),vote_changes=int((votes[a]!=baseline).sum()),
            **correct_test(votes[a]==truth,baseline==truth)))
        for j,i in enumerate(ix):
            key=docs[a,j]
            if key:
                assert key in listing(t,i)
                assert valid(doc(key),PLACES[t],v["times"][i],v["end"][i])
            if name not in VIEWS:continue
            out["reads"].append(dict(task=t,id=z["ids"][j],date=z["dates"][j],arm=name,route=z["route"][a,j],
                uid=key,source=doc(key)["source"] if key else "",available=int(doc(key)["ts"]) if key else "",
                cutoff=z["times"][j],new=int(extra[j]),text=int(texts[j]),verdict=verdict[a,j],
                original=votes[default,j],vote=votes[a,j],changed=changed[j],prior=p[0,:,j].mean(0).tolist(),
                posterior=p[a,:,j].mean(0).tolist(),corrected=int(votes[a,j]==truth[j])-int(baseline[j]==truth[j])))
    for left,right in COMPARE:
        a,b=map(ARMS.index,(left,right))
        out["changes"].append(dict(task=t,left=left,right=right,n=n,docs=int((docs[a]!=docs[b]).sum()),
            probability=int((p[a]!=p[b]).any(axis=(0,2)).sum()),seeds=int((pred[a]!=pred[b]).sum()),
            vote=int((votes[a]!=votes[b]).sum()),**correct_test(votes[a]==truth,votes[b]==truth)))
    for j,i in enumerate(ix):
        out["matched"].append(dict(task=t,id=z["ids"][j],date=z["dates"][j],n_arms=len(ARMS),
                      **{"vote_"+name:int(votes[a,j]) for a,name in enumerate(ARMS)}))


def simulate():
    assert not COMPLETE.exists()
    out=defaultdict(list)
    if FORECAST.is_file():groups=verify()
    else:
        groups={}
        gen=np.random.default_rng(SEED)
        for t in TASKS:
            ix=points(t,"cal")
            k=len(SPEC[t]["classes"])
            p=gen.random((len(ARMS),3,len(ix),k))
            p/=p.sum(-1,keepdims=True)
            groups[t]=dict(p=p,pred=p.argmax(-1),dates=view(t)["dates"][ix])
    y={t:np.arange(len(points(t,"cal")))%len(SPEC[t]["classes"]) for t in TASKS}
    y[TASKS[-1]][:]=0
    aggregate(out,groups,y,41)
    if FORECAST.is_file():
        for t in TASKS:
            detail(out,t,groups[t],y[t])
            for p in STAGES:query_stats(out,t,p)
    print({k:len(v) for k,v in out.items()})


def validate():
    v=read(COMPLETE)
    assert v["config"]==sha(MANIFEST) and v["frozen"]==sha(FORECAST)
    assert v["design"]==design() and v["missing"]==0 and v["n"]==SIZES["cal"]
    for f,hash_ in v["files"].items():assert sha(D/f)==hash_
    return v


def assess():
    if COMPLETE.exists():return validate()
    start=monotonic()
    bank=verify()
    out=defaultdict(list)
    for t in TASKS:
        for phase in STAGES:query_stats(out,t,phase)
    assert len(out["queries"])==sum(SIZES.values())
    y={t:labels(t,"cal") for t in TASKS}
    for t in TASKS:detail(out,t,bank[t],y[t])
    assert len({(r["task"],r["id"]) for r in out["matched"]})==SIZES["cal"]
    aggregate(out,bank,y,REPS)
    files={k+".csv":table(D/(k+".csv"),v) for k,v in out.items()}
    publish(COMPLETE,dict(files=files,config=sha(MANIFEST),frozen=sha(FORECAST),design=sha(PLAN_SPECS),
        seed=SEED,seeds=SEEDS,n=SIZES["cal"],missing=0,arms=len(ARMS),pairs=len(COMPARE),utc=utc(),
        seconds=monotonic()-start,note="Descriptive training calibration only. Not a previously unseen sample.",
        contains_test_labels=False,old_reviews_accessed=False))
    return validate()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("simulate","assess","verify"))
    args=cli.parse_args()
    with GUARD.open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        if args.mode=="simulate":simulate()
        elif args.mode=="assess":print(assess()["n"])
        else:print("verified",validate()["n"])
