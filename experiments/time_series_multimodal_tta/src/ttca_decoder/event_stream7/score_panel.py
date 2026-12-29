"""One paired, train-period historical review. No entry point loads original evaluation labels."""
from freeze_panel import checked
from confirmation import *
from collections import defaultdict
from fcntl import flock,LOCK_EX,LOCK_NB
from unittest.mock import patch
from argparse import ArgumentParser
from check_base import vote
from scores import correct_test
from passages import readable
import evaluate_free as ev

DEST=SCORE.parent
FOCAL=("regular","agent","combined","refined","auto_best","auto_same","combined_auto",
       "combined_best","combined_value","blind","article","article_auto","branch","auto_equal")


def aggregate(out,bank,truth,arms,reps):
    # Same methods and date blocks across all seeds. Keep unavailable AUROCs unavailable.
    with patch.multiple(ev,ARMS=tuple(arms),VARIANTS=("fixed",),PAIRS=PAIRS,PRIMARY=PRIMARY):
        ev.aggregate(out,bank,truth,reps)
    assert len(out["seeds"])==len(arms)*8*len(SEEDS)
    assert sum(bool(r["primary"]) for r in out["paired"])==len(PRIMARY)


def audits(out,t,z,y,arms):
    names=list(arms)
    p,pred,docs,why=z["p"],z["pred"],z["docs"],z["reason"]
    k=p.shape[-1]
    votes=np.stack([vote(x,k) for x in pred])
    n=len(y)
    assert n==len(z["ids"])
    for a,action in enumerate(QUERIES):
        entries=read(target(action,"review",t))["rows"]
        status=Counter(x["status"] for x in entries)
        eligible=len(entries) if action=="branch" else n
        assert len(entries)==eligible and set(status)<={"search","stop","invalid"}
        out["requests"].append(dict(task=t,action=action,n=n,requested=eligible,
             not_applicable=n-eligible,search=status["search"],stop=status["stop"],invalid=status["invalid"],
             missing=eligible-len(entries),unique_queries=len({r["query"] for r in entries if r["query"]})))
    for a,name in enumerate(names):
        ref=names.index("regular_balanced" if arms[name]["decide"]=="balanced" else "regular")
        changed=(p[a]!=p[ref]).any(axis=(0,2))
        seen=docs[a]!=""
        update=why[a]=="update"
        assert not np.any(changed&~update.any(1))
        stats=correct_test(votes[a]==y,votes[ref]==y)
        out["audit"].append(dict(task=t,arm=name,n=n,reference=names[ref],read=int(seen.sum()),
            no_read=int((~seen.any(1)).sum()),second=int(seen[:,1].sum()),missing=0,
            updates=int(update.sum()),no_measurement=int((why[a]=="no_measurement").sum()),
            no_contrast=int((why[a]=="no_contrast").sum()),masked=int((why[a]=="payload_removed").sum()),
            insufficient=int((why[a]=="insufficient_past").sum()),p_changed=int(changed.sum()),
            read_no_change=int((~changed&seen.any(1)).sum()),exact_fallback=int((~changed).sum()),
            body_used=int((update&(z["view"][a]=="body")).sum()),
            vote_changes=int((votes[a]!=votes[ref]).sum()),seed_flips=int((pred[a]!=pred[ref]).sum()),
            average_tv=float(abs(p[a]-p[ref]).sum(-1).mean()/2),**stats))
        for j,r in zip(*np.nonzero(seen),strict=True):
            uid=str(docs[a,j,r])
            d=record(uid)
            offset=z["offsets"][a,j,r]
            assert d["ts"]<=z["times"][j]
            out["reads"].append(dict(task=t,id=z["ids"][j],arm=name,rank=r+1,uid=uid,kind=d["kind"],
                source=d["source"],prose=readable(d),ts=d["ts"],cutoff=z["times"][j],
                method=z["view"][a,j,r],reason=why[a,j,r],start=offset[0],end=offset[1],
                past_count=z["support_n"][a,j,r],vote_before=votes[ref,j],vote_after=votes[a,j],
                correction=int(votes[a,j]==y[j])-int(votes[ref,j]==y[j]),p_changed=int(changed[j]),
                tv=float(np.abs(p[a,:,j]-p[ref,:,j]).sum(-1).mean()/2)))
    for left,right in PAIRS:
        a,b=names.index(left),names.index(right)
        unique=(docs[a]!="")&(docs[a,:,:,None]!=docs[b,:,None,:]).all(-1)
        changed=(p[a]!=p[b]).any(axis=(0,2))
        unequal=(np.sort(docs[a],axis=1)!=np.sort(docs[b],axis=1)).any(1)
        out["changes"].append(dict(task=t,left=left,right=right,n=n,
            other_set=int(unequal.sum()),unique_reads=int(unique.sum()),
            unique_used=int((unique&(why[a]=="update")).sum()),p_changed=int(changed.sum()),
            votes_changed=int((votes[a]!=votes[b]).sum()),changed_seed_votes=int((pred[a]!=pred[b]).sum()),
            **correct_test(votes[a]==y,votes[b]==y)))
    for pos,key in enumerate(z["ids"]):
        out["matched"].append(dict(task=t,id=key,date=z["dates"][pos],assigned=len(arms),
            **{k:int(votes[names.index(k),pos]) for k in FOCAL}))


def validate():
    assert SCORE.is_file()
    meta=read(SCORE)
    assert meta["lock"]==sha(LOCK) and meta["predictions"]==sha(SEAL) and meta["prior"]==previous()
    assert meta["n"]==TOTAL["review"] and meta["missing"]==0
    for name,sig in meta["files"].items():assert sha(DEST/name)==sig
    return meta


def assess():
    if SCORE.exists():return validate()
    assert SEAL.exists() and LOCK.exists() and read(SEAL)["review_labels"]==False
    bank=checked()
    arms=read(LOCK)["arms"]
    start=monotonic()
    out=defaultdict(list)
    truth={t:labels(t,"review") for t in TASKS}
    for t in TASKS:audits(out,t,bank[t],truth[t],arms)
    assert len(out["matched"])==TOTAL["review"]==len({(r["task"],r["id"]) for r in out["matched"]})
    aggregate(out,bank,truth,arms,REPS)
    files={name+".csv":table(DEST/(name+".csv"),v) for name,v in out.items()}
    publish(SCORE,dict(files=files,lock=sha(LOCK),predictions=sha(SEAL),prior=previous(),n=TOTAL["review"],
        missing=0,arms=len(arms),groups=len(PAIRS),blocks=BLOCKS,draws=REPS,stage=COHORT,
        seeds=SEEDS,seconds=monotonic()-start,utc=utc(),generation_repeats=1,
        role="One internal replay. Material used by older training is not a pristine external sample.",
        inference="Equal-weight tasks and mean over fitted seeds. Block resampling by shared dates. "
        "Exact paired test uses pooled correctness of three-seed majority votes, not F1. "
        "A non-estimable task AUROC makes the equal-seven AUROC undefined."))
    return validate()


def simulate():
    assert not LOCK.exists() and not SEAL.exists()
    # Mechanics only. Fabricated labels, dates, queries and scores cannot influence model selection.
    rng=np.random.default_rng(SEED)
    arms=make_arms(choices())
    bank,truth={},{}
    for j,t in enumerate(TASKS):
        n=len(rows(t,"review"))
        k=len(SPEC[t]["classes"])
        truth[t]=np.zeros(n,dtype=int) if j in (3,6) else np.arange(n)%k
        p=rng.random((len(arms),len(SEEDS),n,k))
        p/=p.sum(-1,keepdims=True)
        bank[t]=dict(p=p,pred=p.argmax(-1),dates=np.arange(n).astype("str"))
    out=defaultdict(list)
    aggregate(out,bank,truth,arms,53)
    assert all(x["auroc"] is None for x in out["metrics"] if x["task"]=="equal7")
    print("Synthetic panel OK",len(out["paired"]))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stage",choices=("simulate","assess","verify"))
    args=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    with (OUT/"assessment.lock").open("a+") as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if args.stage=="simulate":simulate()
        elif args.stage=="assess":print("completed",assess()["n"])
        else:print("verified",validate()["n"])
