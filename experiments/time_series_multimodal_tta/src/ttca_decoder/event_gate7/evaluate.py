"""Evaluate only the predeclared training-period replay. Never score the previous assessment or endpoint."""
from time import monotonic
from collections import defaultdict
import numpy as np
from gate_io import (TASKS,SEEDS,OUT,PRIOR,LOCK,FREEZE,SCORE,CHECK,sha,read,publish,table,csvrows,
                    vote,utc,labels,prediction,verify_score)
from replay import validate,ARMS,PRIMARY,PAIR,OLD,NEW,PLANS
from evidence_bound import ABSENT,UNRELATED,AMBIGUOUS,CONTRADICTED,ACCEPTED
from scores import time_blocks,correct_test
from paired import draws,MEASURES
from score_locked import bounds
from check_base import stats
from study_config import CLOCK

MEAS=(*MEASURES,"brier")
D=SCORE.parent


def check_bank():
    config=validate()
    freeze=read(FREEZE)
    assert freeze["lock"]==sha(LOCK) and freeze["n"]==643
    bank={}
    for t in TASKS:
        z=prediction(t)
        assert tuple(z["arms"])==ARMS and tuple(z["seeds"])==SEEDS
        assert len(z["ids"])==config["parts"][t][CHECK]["count"]
        assert len(set(z["dates"]))==len(z["ids"])
        assert freeze["receipts"][t]==sha(OUT/"predictions"/(t+".json"))
        assert np.isfinite(z["p"]).all() and (z["p"]>0).all()
        np.testing.assert_allclose(z["p"].sum(-1),1.,rtol=0,atol=1.e-10)
        np.testing.assert_array_equal(z["columns"][0]>=0,z["columns"][1]>=0)
        np.testing.assert_array_equal(z["columns"][0,:,:,0],z["columns"][3,:,:,0])
        np.testing.assert_array_equal(z["columns"][0]>=0,z["columns"][5]>=0)
        assert np.all((z["documents"]>=0)==(z["columns"]>=0))
        bank[t]=z
    assert sum(len(v["ids"]) for v in bank.values())==643
    return config,bank


def boot(z,y,w):
    k=z["p"].shape[-1]
    a=draws(y,z["pred"],z["p"],w)
    assert np.isfinite(a[0,:,:,:4]).all()
    if len(np.unique(y))==k:
        r=stats(y,z["pred"].reshape(-1,len(y)),z["p"].reshape(-1,len(y),k))
        np.testing.assert_allclose(r,a[0].reshape(-1,len(MEASURES)),atol=1.e-8)
    loss=.5*((z["p"]-np.eye(k)[y])**2).sum(-1)
    b=(w@loss.reshape(-1,len(y)).T).reshape(*a.shape[:-1],1)/len(y)
    return np.concatenate([a,b],axis=-1)


def fnum(x):
    return float(x) if np.isfinite(x) else None


def summarize(out,task,block,draw,seed_values,correct):
    n=correct.shape[1]
    if block==8:
        for j,arm in enumerate(ARMS):
            r=dict(task=task,n=n,arm=arm)
            for i,label in enumerate(MEAS):
                x=draw[:,j,i]
                lo,hi,num=bounds(x)
                r.update({label:fnum(x[0]),label+"_sd":fnum(seed_values[j,:,i].std(ddof=1)),
                    label+"_lo":lo,label+"_hi":hi,label+"_valid":num})
            out["metrics"].append(r)
            for sid,seed in enumerate(SEEDS):
                out["seeds"].append(dict(task=task,n=n,arm=arm,seed=seed,**dict(zip(MEAS,
                    map(fnum,seed_values[j,sid]),strict=True))))
    for left,right in PAIR:
        i,j=ARMS.index(left),ARMS.index(right)
        v=draw[:,i]-draw[:,j]
        test=correct_test(correct[i],correct[j])
        main=(left,right) in PRIMARY and block==8 and task=="equal7"
        family=len(PRIMARY) if main else len(PAIR)
        item=dict(task=task,block=block,n=n,left=left,right=right,**test,
             mcnemar_adjusted=min(1.,test["mcnemar_p"]*family),primary=main)
        for k,label in enumerate(MEAS):
            low,high,count=bounds(v[:,k])
            item.update({label:fnum(v[0,k]),label+"_lo":low,label+"_hi":high,label+"_valid":count})
        low,high,_=bounds(v[:,0],family)
        item.update(f1_adjusted_lo=low,f1_adjusted_hi=high)
        out["paired"].append(item)


def trace(out,t,z,y):
    k=z["p"].shape[-1]
    base=ARMS.index("base")
    prior=z["p"][base]
    oldvote=vote(z["pred"][base],k)
    for j,arm in enumerate(PLANS):
        old,new=ARMS.index(OLD[j]),ARMS.index(NEW[j])
        r=z["reason"][j]
        read_doc=r!=ABSENT
        nonempty=read_doc.any(-1)
        null=nonempty&((r==UNRELATED)|(~read_doc)).all(-1)
        used=(r==ACCEPTED).any(-1)
        lam=np.ptp(z["delta"][j],axis=2)
        cap=z["cap"][j].max(-1)
        assert np.all(lam<=cap+1.e-12)
        def changed(i):
            return np.max(np.abs(z["p"][i]-prior),axis=-1)>1.e-10
        original=changed(old)
        current=changed(new)
        assert not np.any(current&null)
        assert not np.any(current&~used)
        np.testing.assert_array_equal(z["pred"][new][~used],z["pred"][base][~used])
        before=vote(z["pred"][old],k)
        after=vote(z["pred"][new],k)
        eq_d=null.all(0)
        out["funnel"].append(dict(task=t,plan=arm,n=len(y),assigned=3*len(y),
            reads=int(read_doc.sum()),origins=int(nonempty.sum()),no_read=int((~nonempty).sum()),
            under24=int(((z["age"][j]<=24)&read_doc).sum()),unrelated=int((r==UNRELATED).sum()),
            ambiguous=int((r==AMBIGUOUS).sum()),opposite_or_zero=int((r==CONTRADICTED).sum()),
            accepted=int((r==ACCEPTED).sum()),retained_draws=int(used.sum()),
            no_link_draws=int(null.sum()),old_moved_on_no_link=int((null&original).sum()),
            moved_on_no_link=int((null&current).sum()),exact_fallback=int((z["p"][new]==prior).all(-1).sum()),
            old_moved=int(original.sum()),new_moved=int(current.sum()),
            old_delta_abs=float(abs(z["p"][old]-prior).max(-1).sum()),
            new_delta_abs=float(abs(z["p"][new]-prior).max(-1).sum()),
            max_increment=float(abs(z["p"][new]-prior).max()),max_log_odds=float(lam.max()),
            old_vote_flips=int((before!=oldvote).sum()),vote_flips=int((after!=oldvote).sum()),
            old_harm_d=int(((oldvote==y)&(before!=y)&eq_d).sum()),
            old_fix_d=int(((oldvote!=y)&(before==y)&eq_d).sum()),
            new_harm_d=int(((oldvote==y)&(after!=y)&eq_d).sum()),
            new_fix_d=int(((oldvote!=y)&(after==y)&eq_d).sum()),
            new_fixes=int(((oldvote!=y)&(after==y)).sum()),new_harms=int(((oldvote==y)&(after!=y)).sum())))
        for pos,identifier in enumerate(z["ids"]):
            if j!=0:
                continue
            out["cases"].append(dict(task=t,id=identifier,date=str(z["dates"][pos]),
                target=int(y[pos]),base_vote=int(oldvote[pos]),previous_vote=int(before[pos]),
                bounded_vote=int(after[pos]),all_d=bool(eq_d[pos]),
                old_signed_gain=int(before[pos]==y[pos])-int(oldvote[pos]==y[pos]),
                new_signed_gain=int(after[pos]==y[pos])-int(oldvote[pos]==y[pos])))
            for s,seed in enumerate(SEEDS):
                common=dict(task=t,id=identifier,seed=seed,prior=prior[s,pos].tolist(),
                    previous=z["p"][old,s,pos].tolist(),bounded=z["p"][new,s,pos].tolist(),
                    y=int(y[pos]),base_class=int(z["pred"][base,s,pos]),
                    old_class=int(z["pred"][old,s,pos]),new_class=int(z["pred"][new,s,pos]),
                    noop=bool(np.array_equal(prior[s,pos],z["p"][new,s,pos])))
                for d in range(2):
                    q=(j,s,pos,d)
                    out["articles"].append(dict(**common,slot=d+1,doc=int(z["documents"][q]),
                        age_hours=fnum(z["age"][q]),reader=int(z["choice"][q]),
                        margin=float(z["margin"][q]),old_projected=float(z["value"][q]),
                        limit=float(z["cap"][q]),applied=float(z["strength"][q]),reason=int(r[s,pos,d])))


def crosscheck(rows):
    src=csvrows(PRIOR/"screen.csv")
    for r in src:
        t=r["task"]
        assert int(r["n"])==next(u["n"] for u in rows if u["task"]==t)
    # Validate baseline identity on the two available earlier comparator records.
    for fname,arm,key in (("utility_grid.csv","rolling_legacy","adaptive/joint/1"),
                          ("conditional_grid.csv","strong_auto","surprise_auto")):
        for r in csvrows(PRIOR/fname):
            if r["arm"]==key:
                q=next(it for it in rows if it["task"]==r["task"] and it["arm"]==arm)
                for name in ("f1","auroc"):
                    np.testing.assert_allclose(q[name],float(r[name]),rtol=0,atol=1.e-8)


def main():
    if SCORE.exists():
        print("verified existing evaluation",verify_score()["utc"])
        return
    start=monotonic()
    cfg,bank=check_bank()
    out=defaultdict(list)
    truth={t:labels(t,CHECK) for t in TASKS}
    for t,z in bank.items():
        trace(out,t,z,truth[t])
    calendars={t:z["dates"].tolist() for t,z in bank.items()}
    for block in cfg["blocks"]:
        weights=time_blocks(calendars,CLOCK,block,cfg["reps"])
        averages,seeds,corr=[],[],[]
        for t,z in bank.items():
            y=truth[t]
            x=boot(z,y,weights[t])
            correct=np.stack([vote(v,z["p"].shape[-1])==y for v in z["pred"]])
            averages.append(x.mean(axis=2))
            seeds.append(x[0].copy())
            corr.append(correct)
            summarize(out,t,block,averages[-1],seeds[-1],correct)
            del x
        summarize(out,"equal7",block,np.mean(averages,axis=0),np.mean(seeds,axis=0),np.concatenate(corr,axis=1))
        print(utc(),"completed paired training-only block",block,flush=True)
    assert len(out["metrics"])==8*len(ARMS) and len(out["paired"])==8*len(PAIR)*len(cfg["blocks"])
    assert len(out["cases"])==643 and len(out["articles"])==643*3*2
    assert len(out["funnel"])==len(PLANS)*7
    crosscheck(out["metrics"])
    saved={k+".csv":table(D/(k+".csv"),v) for k,v in out.items()}
    publish(SCORE,dict(outputs=saved,freeze=sha(FREEZE),utc=utc(),seconds=monotonic()-start,
            matched=643,source="historically reused inner calibration, not a new holdout",
            endpoint_access=False,comparison_outcomes_access=False))
    print(utc(),"verified 643",verify_score()["seconds"])


if __name__=="__main__":
    main()
