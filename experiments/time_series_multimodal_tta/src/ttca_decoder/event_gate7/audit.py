"""Audit already frozen outputs using the existing tables. Never reread their outcomes."""
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax
from gate_io import (OUT,PRIOR,PARENT,AUDIT,TASKS,SEEDS,sha,read,publish,utc,pinned,matrix,
                    inside,LEARN,CHECK,table,csvrows,vote)


def old_seals():
    d=PRIOR/"assessment"
    note=read(d/"report.json")
    c=read(d/"complete.json")
    scope=read(d/"scope.json")
    assert note["assessment"]==sha(d/"complete.json")
    assert sha(d/"summary.md")==sha(Path(note["note"]))==note["sha256"]
    assert c["scope"]==sha(d/"scope.json") and scope["lock"]==sha(PARENT)
    for k,v in c["tables"].items():
        assert sha(d/k)==v
    assert c["endpoint_scores"]==0 and c["blind"]==1782 and c["n"]==1067
    for stage,n,m in (("cal",1067,84),("paper",1782,79)):
        rec=PRIOR/stage/"frozen.json"
        assert sha(rec)==scope["seals"][stage]
        k=read(rec)
        assert k["n"]==n and len(k["methods"])==m and k["target_labels_loaded"] is False
        for key,v in k["files"].items():
            path=rec.parent/key
            assert sha(path)==v and sha(path.with_suffix(".npz"))==read(path)["data"]
    for t in TASKS:
        ref=read(PRIOR/"cal/encoder"/(t+".json"))
        for seed in SEEDS:
            f,=(PRIOR/"comparator/d64_lr-1e4_bs16_ep100_pat5_k5_s2022-26"/t).glob(f"*_seed-{seed}.json")
            q=read(f)
            assert sha(f)==ref["seeds"][str(seed)] and q["data"]==sha(f.with_suffix(".npz"))
            assert q["device"]["name"].endswith("RTX 3090") and q["training"]["seed"]==seed
    return c,scope


def inspect(t,paired):
    # No individual outcomes from the earlier review. Use probability arrays, archived document votes
    # and published task-level matched counts. Neither the trained preference head nor 9B runs here.
    z=matrix("cal",t,"predictions")
    q=matrix("cal",t,"impact")
    np.testing.assert_array_equal(z["ids"],q["ids"])
    n=len(z["ids"])
    row=np.arange(n)[None,:,None]
    a=z["columns"][list(z["plans"]).index("credit")]
    valid=a>=0
    w=softmax(q["logits"][row,a].astype(float),axis=-1)
    age=q["age"][row,a]
    assert np.all((age[valid]>0)&(age[valid]<=336))
    label=w.argmax(-1)
    miss=~valid.any(-1)
    null=valid.any(-1)&((label==3)|(~valid)).all(-1)
    neutral=null.all(0)
    clean=np.sort(w,axis=-1)
    confidence=clean[...,-1]-clean[...,-2]
    i=list(z["arms"]).index("base")
    j=list(z["arms"]).index("credit")
    p=z["p"][i]
    delta=np.abs(p-z["p"][j]).max(-1)
    assert not np.any(delta[miss]>1e-10)
    k=p.shape[-1]
    actual=(vote(z["pred"][i],k)!=vote(z["pred"][j],k))
    r=paired[t,"credit"]
    fixes,harms=int(r["fixes"]),int(r["harms"])
    neutral_change=int((neutral&actual).sum())
    other=int((~neutral&actual).sum())
    a0=list(z["arms"]).index("now_credit")
    direct=vote(z["pred"][i],k)!=vote(z["pred"][a0],k)
    margin=w[...,3]-(w[...,:3]).max(-1)
    word=(np.less(label,2)|((label==2)&(k==3)))&valid
    moved=np.log(np.maximum(z["p"][j],1e-15)/np.maximum(p,1e-15))
    tilt=moved[...,-1]-moved[...,0]
    sign=np.where(label==0,-1,np.where(label==1,1,0))*valid
    same=abs(sign.sum(-1))==valid.sum(-1)
    contra=same&(tilt*sign.sum(-1)<-1.e-10)
    return dict(task=t,n=n,all_d_origins=int(neutral.sum()),changes=int(actual.sum()),
           neutral_changes=neutral_change,nonneutral_changes=other,fixes=fixes,harms=harms,
           lower_fixes=max(0,fixes-other),upper_fixes=min(fixes,neutral_change),
           lower_harms=max(0,harms-other),upper_harms=min(harms,neutral_change),
           direct_changes=int(direct.sum()),direct_neutral_changes=int((direct&neutral).sum()),
           read_draws=int(valid.sum()),d_draws=int(((label==3)&valid).sum()),
           applicable_draws=int(word.sum()),under24_draws=int(((age<=24)&valid).sum()),
           timely_applicable=int((word&(age<=24)).sum()),all_d_draws=int(null.sum()),
           moved_despite_d=int((null&(delta>1.e-10)).sum()),absolute_d_sum=float(delta[null].sum()),
           d_margin_sum=float(margin[valid&(label==3)].sum()),
           margin_sum=float(confidence[word].sum()),contra=int(contra.sum()),
           direction_comparable=int((same&~miss).sum()),unread=int(miss.sum()),
           read_exact_fallback=int((~miss&(delta<=1.e-10)).sum()),
           no_read_probability_fallback=int((miss&(delta<=1.e-10)).sum()),
           no_read_class_change=int((miss&(z["pred"][i]!=z["pred"][j])).sum()))


def run():
    if AUDIT.exists():
        assert read(AUDIT)["code"]==sha(Path(__file__))
        return
    begin=monotonic()
    pinned()
    status,scope=old_seals()
    screen=read(PRIOR/"screen.json")
    assert screen["file"]==sha(PRIOR/"screen.csv")
    pre=csvrows(PRIOR/"screen.csv")
    preflight=[]
    # This is the identical baseline and chronological inner split. Reuse its exact preflight.
    for r in pre:
        t=r["task"]
        assert int(r["n"])==len(inside(t,CHECK))
        print(t,"kappa",r["kappa"],"ba",r["balanced_accuracy"],"permutation",r["permutation_p"],
              "eligible",r["rank"])
        preflight.append(dict(**r,learn=len(inside(t,LEARN))))
    assert len(preflight)==7 and sum(int(q["n"]) for q in preflight)==643
    assert sum(x["learn"] for x in preflight)==631
    paired={(r["task"],r["left"]):r for r in csvrows(PRIOR/"assessment/paired.csv")
           if r["right"]=="base" and r["block"]=="8"}
    detail=[inspect(t,paired) for t in TASKS]
    sums={k:sum(row[k] for row in detail) for k in detail[0] if k!="task"}
    print("Audit on existing outputs",sums)
    files={"preflight.csv":table(OUT/"preflight.csv",preflight),"previous.csv":table(OUT/"previous.csv",detail)}
    publish(AUDIT,dict(files=files,parent=sha(PARENT),scope=scope["seals"],assessment=sha(PRIOR/"assessment/complete.json"),
            sums=sums,code=sha(Path(__file__)),utc=utc(),seconds=monotonic()-begin))


if __name__=="__main__":
    run()
