"""One paired assessment of the new chronological replay, after both seals."""
from argparse import ArgumentParser
from collections import defaultdict
from time import monotonic
import numpy as np

from scope_io import (TASKS, SEEDS, SEED, MATERIAL, FREEZE, SCORE, PRE, LOCK, sha, digest, publish,
                      read, table, verify_files, utc, vote)
from scope_preflight import truth
from scope_check import REASON, NO_DOC, MATCHED, UNSPECIFIED
from issue_scope import (BEFORE, AFTER, ACTIONS, ARMS, PRIMARY, PAIRS, validate, sealed)
from evaluate import boot, fnum, MEAS
from evidence_bound import ACCEPTED
from scores import correct_test, time_blocks
from score_locked import bounds
from study_config import CLOCK


def banks():
    cfg=validate()
    m=verify_files(MATERIAL)
    f=verify_files(FREEZE)
    assert m["protocol"]==f["protocol"]==sha(LOCK) and f["materials"]==sha(MATERIAL)
    assert not m["validation_labels_used"] and not f["validation_labels_used"]
    bank={}
    for t in TASKS:
        mat=sealed(MATERIAL,t)
        z=sealed(FREEZE,t)
        assert tuple(z["seeds"])==SEEDS and tuple(z["plans"])==ACTIONS
        assert tuple(z["arms"])==ARMS and tuple(mat["plans"])==ACTIONS
        assert digest(z["ids"].tolist())==cfg["parts"][t]["check"]["ids"]
        for key in ("ids","dates","seeds"):
            np.testing.assert_array_equal(mat[key],z[key])
        assert len(set(z["dates"]))==len(z["ids"]) and np.all(np.diff(mat["times"])>=0)
        assert np.isfinite(z["p"]).all() and (z["p"]>0).all()
        assert np.isin(z["pred"],np.arange(z["p"].shape[-1])).all()
        assert np.isfinite(mat["logits"]).all() and mat["logits"].shape[-1]==4
        np.testing.assert_allclose(z["p"].sum(-1),1,rtol=0,atol=1.e-10)
        np.testing.assert_array_equal(z["p"][1],mat["base"])
        np.testing.assert_array_equal(z["scope"]!=NO_DOC,mat["documents"]>=0)
        np.testing.assert_array_equal(mat["documents"][0]>=0,mat["documents"][1]>=0)
        np.testing.assert_array_equal(mat["documents"][0]>=0,mat["documents"][5]>=0)
        for j in (3,4,5):
            np.testing.assert_array_equal(mat["documents"][0,:,:,0],mat["documents"][j,:,:,0])
        keep=(z["scope"]==MATCHED)|(z["scope"]==UNSPECIFIED)
        np.testing.assert_array_equal(keep & (z["before"]==ACCEPTED),z["after"]==ACCEPTED)
        for j,name in enumerate(AFTER):
            idle=~(z["after"][j]==ACCEPTED).any(-1)
            idx=ARMS.index(name)
            for key in ("p","pred"):
                np.testing.assert_array_equal(z[key][idx][idle],z[key][1][idle])
        bank[t]=(mat,z)
    assert sum(len(z["ids"]) for _,z in bank.values())==256
    return cfg,bank


def summary(out,task,block,draw,seeds,correct):
    n=correct.shape[-1]
    if block==8:
        for j,name in enumerate(ARMS):
            r=dict(task=task,n=n,arm=name)
            for h,measure in enumerate(MEAS):
                x=draw[:,j,h]
                lo,hi,count=bounds(x)
                r.update({measure:fnum(x[0]),measure+"_sd":fnum(seeds[j,:,h].std(ddof=1)),
                          measure+"_lo":lo,measure+"_hi":hi,measure+"_valid":count})
            out["metrics"].append(r)
            for s,seed in enumerate(SEEDS):
                out["seeds"].append(dict(task=task,n=n,arm=name,seed=seed,
                   **dict(zip(MEAS,map(fnum,seeds[j,s]),strict=True))))
    for left,right in PAIRS:
        a,b=ARMS.index(left),ARMS.index(right)
        delta=draw[:,a]-draw[:,b]
        flag=block==8 and task=="equal7" and (left,right) in PRIMARY
        tests=len(PRIMARY) if flag else len(PAIRS)
        exact=correct_test(correct[a],correct[b])
        row=dict(task=task,n=n,block=block,left=left,right=right,primary=flag,**exact,
                 mcnemar_adjusted=min(1.,exact["mcnemar_p"]*tests))
        for h,name in enumerate(MEAS):
            lo,hi,count=bounds(delta[:,h])
            row.update({name:fnum(delta[0,h]),name+"_lo":lo,name+"_hi":hi,name+"_valid":count})
        row["f1_adjusted_lo"],row["f1_adjusted_hi"],_=bounds(delta[:,0],tests)
        out["paired"].append(row)
    def gap(names):
        return draw[:,ARMS.index(names[0])]-draw[:,ARMS.index(names[1])]
    contrast=gap(AFTER)-gap(BEFORE)
    for i,name in enumerate(MEAS):
        lo,hi,count=bounds(contrast[:,i])
        out["interaction"].append(dict(task=task,n=n,block=block,metric=name,
                                difference=fnum(contrast[0,i]),lo=lo,hi=hi,valid=count))


def trace(out,t,mat,z,y):
    votes=np.stack([vote(h,z["p"].shape[-1]) for h in z["pred"]])
    ix=ARMS.index
    yhot=np.eye(z["p"].shape[-1])[y]
    loss=.5*((z["p"]-yhot)**2).sum(-1)
    base=ix("base")
    for j,plan in enumerate(ACTIONS):
        a,b=ix(BEFORE[j]),ix(AFTER[j])
        documents=mat["documents"][j]
        flags=z["scope"][j]
        read_doc=documents>=0
        prior=z["before"][j]==ACCEPTED
        used=z["after"][j]==ACCEPTED
        absent=~read_doc.any(-1)
        ignored=~used.any(-1)
        changed=np.any(z["p"][a]!=z["p"][b],axis=-1)
        exact=np.all(z["p"][b]==z["p"][base],axis=-1)
        assert not (ignored & ~exact).any()
        assert not (changed & ~(prior & ~used).any(-1)).any()
        gain=loss[a]-loss[b]
        improve=correct_test(votes[b]==y,votes[a]==y)
        now=correct_test(votes[b]==y,votes[base]==y)
        other=1 if j==0 else 0
        unequal=(documents!=mat["documents"][other]).any(-1)
        alt=ix(AFTER[other])
        different=(np.abs(z["p"][b]-z["p"][alt]).max(-1)>1.e-10)
        out["counts"].append(dict(task=t,plan=plan,n=len(y),draws=3*len(y),reads=read_doc.sum(),
            no_read=absent.sum(),rejected_after_read=(ignored&~absent).sum(),exact_fallback=exact.sum(),
            actual_probability_change=(~exact).sum(),old_accepted=prior.sum(),accepted=used.sum(),
            removed=(prior&~used).sum(),scoped_changes=changed.sum(),better=(gain>1.e-10).sum(),
            worse=(gain< -1.e-10).sum(),old_fixes=improve["fixes"],old_harms=improve["harms"],
            fixes=now["fixes"],harms=now["harms"],old_vote_changes=(votes[b]!=votes[a]).sum(),
            vs_base_votes=(votes[b]!=votes[base]).sum(),missing=(~np.isfinite(z["p"][b]).all(-1)).sum(),
            invalid_scores=(read_doc & ~np.isfinite(mat["logits"][j]).all(-1)).sum(),
            reference=ACTIONS[other],different_reads=unequal.sum(),different_probabilities=different.sum(),
            different_decisions=(z["pred"][b]!=z["pred"][alt]).sum(),different_votes=(votes[b]!=votes[alt]).sum(),
            **{name:int((flags==k).sum()) for k,name in enumerate(REASON)}))
        for s,i,k in zip(*np.nonzero(read_doc),strict=True):
            pos=(j,s,i,k)
            out["documents"].append(dict(task=t,id=z["ids"][i],date=z["dates"][i],plan=plan,
                seed=SEEDS[s],rank=k+1,doc=documents[s,i,k],hours=mat["age"][pos],
                scope=REASON[flags[s,i,k]],prior_reason=int(z["before"][pos]),
                kept=int(used[s,i,k]),strength=z["strength"][pos],
                prior=z["p"][base,s,i].tolist(),old=z["p"][a,s,i].tolist(),new=z["p"][b,s,i].tolist(),
                row_loss_gain=gain[s,i]))
    for i,uid in enumerate(z["ids"]):
        out["cases"].append(dict(task=t,id=uid,date=z["dates"][i],target=int(y[i]),
                           **{name:int(votes[j,i]) for j,name in enumerate(ARMS)}))
    return votes==y


def synthetic():
    rng=np.random.default_rng(SEED)
    out=defaultdict(list)
    for k in (2,3):
        for y in (np.arange(28)%k,np.zeros(28,int)):
            p=rng.dirichlet(np.ones(k),size=(len(ARMS),3,len(y)))
            w=rng.multinomial(len(y),np.ones(len(y))/len(y),size=54)
            w[0]=1
            act=p.argmax(-1)
            draw=boot(dict(pred=act,p=p),y,w)
            summary(out,"equal7",8,draw.mean(2),draw[0],act[:,0]==y)
    assert len(out["metrics"])==4*len(ARMS)
    assert sum(q["primary"] for q in out["paired"])==4*len(PRIMARY)
    assert out["metrics"][-1]["auroc"] is None
    print("Synthetic metrics and paired uncertainty passed")


def evaluate():
    if SCORE.exists():
        info=verify_files(SCORE)
        assert info["predictions"]==sha(FREEZE)
        print("Verified existing assessment", info["utc"])
        return
    start=monotonic()
    cfg,bank=banks()
    out=defaultdict(list)
    labels={t:truth(t,"check") for t in TASKS}
    hits={t:trace(out,t,*bank[t],labels[t]) for t in TASKS}
    cal={t:z["dates"].tolist() for t,(_,z) in bank.items()}
    for block in cfg["blocks"]:
        weights=time_blocks(cal,CLOCK,block,cfg["reps"])
        av,point=[],[]
        for t,(_,z) in bank.items():
            a=boot(z,labels[t],weights[t])
            av.append(a.mean(axis=2))
            point.append(a[0].copy())
            summary(out,t,block,av[-1],point[-1],hits[t])
            del a
        summary(out,"equal7",block,np.mean(av,axis=0),np.mean(point,axis=0),
                np.concatenate([hits[t] for t in TASKS],axis=1))
        print(utc(),"block",block,"complete",flush=True)
    assert len(out["cases"])==256 and len(out["metrics"])==8*len(ARMS)
    assert len(out["paired"])==8*len(PAIRS)*3 and len(out["counts"])==7*len(ACTIONS)
    assert sum(r["reads"] for r in out["counts"])==len(out["documents"])
    files={k+".csv":table(SCORE.parent/(k+".csv"),rows) for k,rows in out.items()}
    publish(SCORE,dict(files=files,predictions=sha(FREEZE),materials=sha(MATERIAL),seconds=monotonic()-start,
        utc=utc(),n=256,endpoint_access=False,old_select_access=False,selection=False,
        scope="historical chronological diagnostic, not independent or a test result"))
    print("Verified", verify_files(SCORE)["utc"])


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=("synthetic","check","evaluate"))
    mode=ap.parse_args().stage
    if mode=="synthetic":
        synthetic()
    elif mode=="check":
        banks()
        print("Verified all 256 comparisons before scoring")
    else:
        evaluate()
