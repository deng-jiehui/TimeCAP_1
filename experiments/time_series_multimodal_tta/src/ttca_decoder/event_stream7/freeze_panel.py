"""Lock predictions for every method before any review label is made available."""
from confirmation import *
from body_evidence import observe
from passages import checked as checked_passages
from argparse import ArgumentParser
from fcntl import flock,LOCK_EX,LOCK_NB
from embed import items,vector_table,code
import hashlib

ROOT_F=SEAL.parent


def verify_strings(action,split):
    index=INDEX/(action+"_"+split+".json")
    v=read(index)
    assert v["spec"]["code"]==sha(HERE/"embed.py")
    strings={code(s):s for s in items(action,split)}
    assert v["spec"]["ids"]==digest(list(strings)) and len(strings)==v["total"]
    signature=hashlib.sha256()
    for k in strings:signature.update(vector_table()[k].tobytes())
    assert v["hash"]==signature.hexdigest()
    return sha(index)


def manifests(split):
    checked_passages()
    tasks={}
    for action in QUERIES:
        group={}
        for t in TASKS:
            rows_in=cached(action,split,t)
            for r in rows_in:
                assert parse(r["raw"],allow_stop=True)==(r["status"],r["query"])
            if split=="review" and action!="branch":
                assert [r["i"] for r in rows_in]==rows(t,split).tolist()
            group[t]=sha(target(action,split,t))
        key="initial" if (action,split)==("first","dev") else action
        tasks[action]=dict(files=group,index=verify_strings(key,split))
    return tasks


def read_page(t,phase,i,uid,config,lr):
    d=record(uid)
    axis=config["axis"]
    mode=config["method"].removeprefix("text_")
    bounds=(-1,-1)
    n=-1
    if axis in ("full","redact"):
        if readable(d):
            by=mode if mode in {"counter","refine","cold","first","adapt"} else "auto"
            if mode=="question":by="question"
            q=query_for(t,i,by,"dev" if phase=="cal" else "review")
            view="body" if axis=="full" else "header"
            val,bounds,n=observe(t,phase,i,uid,q,view)
            return val,bounds,n,view
        axis="level" if axis=="full" else "header"
    if axis=="none":
        return np.zeros_like(lr[0]),bounds,n,"stripped"
    return lr[MODES.index(axis)],bounds,n,axis


def panel(t,phase,arms):
    z=load(t)
    ix=rows(t,phase)
    freq=prior(t,phase)
    base=z["p"][:,ix]
    plans=routing(t,phase,arms)
    jobs={(i,uid) for i,info in plans.items() for route in info.values() for uid in route}
    lr=guarded(t,phase,jobs,ext=True)
    m,n=len(arms),len(ix)
    p=np.empty((m,*base.shape))
    pred=np.empty(p.shape[:-1],int)
    docs=np.full((m,n,2),"",dtype="U26")
    reason=np.full((m,n,2),"no_read",dtype="U22")
    view=np.full((m,n,2),"",dtype="U12")
    offsets=np.full((m,n,2,2),-1,dtype=int)
    support_n=np.full((m,n,2),-1,dtype=int)
    for a,(name,cfg) in enumerate(arms.items()):
        delta=np.zeros_like(base)
        for j,idx in enumerate(ix):
            i=int(idx)
            for r,uid in enumerate(plans[i][name]):
                d=record(uid)
                assert len(uid)==26 and d["ts"]<=int(z["times"][idx])
                adj,bounds,k,method=read_page(t,phase,i,uid,cfg,lr[i,uid])
                assert adj.shape==base[:,j].shape and np.isfinite(adj).all()
                docs[a,j,r],view[a,j,r]=uid,method
                offsets[a,j,r]=bounds
                support_n[a,j,r]=k
                if method=="stripped":why="payload_removed"
                elif method=="level" and not d["level"]:why="no_measurement"
                elif method in {"body","header"} and 0<=k<2:why="insufficient_past"
                elif not np.ptp(adj,axis=-1).any():why="no_contrast"
                else:why="update"
                reason[a,j,r]=why
                delta[:,j]+=adj
        p[a]=apply(base,delta,cfg["beta"],LOSS_CAP)
        pred[a]=classify(z,p[a],ix,freq,cfg["decide"])
    names=list(arms)
    np.testing.assert_array_equal(p[names.index("regular")],base)
    np.testing.assert_array_equal(p[names.index("stripped")],base)
    np.testing.assert_array_equal(pred[names.index("regular_balanced")],z["pred"][:,ix])
    assert (p>0).all() and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(-1),1.,atol=1e-10)
    assert np.ptp(np.log(p/base),axis=-1).max()<=LOSS_CAP+1e-10
    for j,name in enumerate(names):
        inactive=~(reason[j]=="update").any(-1)
        np.testing.assert_array_equal(p[j][:,inactive],base[:,inactive])
    return dict(arms=names,seeds=SEEDS,ids=z["ids"][ix],dates=z["dates"][ix],times=z["times"][ix],
         p=p,pred=pred,docs=docs,reason=reason,view=view,offsets=offsets,support_n=support_n)


def check_task(t,arms):
    f=ROOT_F/(t+".json")
    meta=read(f)
    assert meta["lock"]==sha(LOCK) and meta["data"]==sha(f.with_suffix(".npz"))
    with np.load(f.with_suffix(".npz"),allow_pickle=False) as src:
        z=dict(src)
    v=load(t)
    ix=rows(t,"review")
    assert z["arms"].tolist()==list(arms) and z["seeds"].tolist()==list(SEEDS)
    assert z["p"].shape==(len(arms),len(SEEDS),len(ix),len(SPEC[t]["classes"]))
    assert z["pred"].shape==z["p"].shape[:-1] and np.isfinite(z["p"]).all()
    assert (z["pred"]>=0).all() and (z["pred"]<z["p"].shape[-1]).all()
    for key in ("ids","dates","times"):np.testing.assert_array_equal(z[key],v[key][ix])
    np.testing.assert_array_equal(z["p"][list(arms).index("regular")],v["p"][:,ix])
    return z


def checked():
    plan=register()
    frozen=read(SEAL)
    assert frozen["lock"]==sha(LOCK) and frozen["base"]==sha(SCREEN)
    assert frozen["files"]=={t:sha(ROOT_F/(t+".json")) for t in TASKS}
    assert frozen["n"]==TOTAL["review"] and frozen["review_labels"]==False
    for a,q in frozen["queries"].items():
        assert q["index"]==sha(INDEX/(a+"_review.json"))
        assert q["files"]=={t:sha(target(a,"review",t)) for t in TASKS}
    bank={t:check_task(t,plan["arms"]) for t in TASKS}
    assert sum(len(z["ids"]) for z in bank.values())==frozen["n"]
    return bank


def freeze():
    if SEAL.exists():
        checked()
        return
    assert LOCK.exists() and not SCORE.exists()
    plan=register()
    start=monotonic()
    manifest=manifests("review")
    files={}
    for t in TASKS:
        f=ROOT_F/(t+".json")
        started=monotonic()
        if not f.exists():
            data=panel(t,"review",plan["arms"])
            key=save_npz(f.with_suffix(".npz"),**data)
            publish(f,dict(lock=sha(LOCK),data=key,utc=utc(),seconds=monotonic()-started))
        z=check_task(t,plan["arms"])
        print(utc(),t,len(z["ids"]),"all arms frozen",flush=True)
        files[t]=sha(f)
    publish(SEAL,dict(lock=sha(LOCK),base=sha(SCREEN),review_labels=False,prior=previous(),
        n=TOTAL["review"],files=files,queries=manifest,utc=utc(),seconds=monotonic()-start))
    checked()


def dev():
    assert not LOCK.exists() and not SEAL.exists()
    from calibrate import vector
    start=monotonic()
    signed=manifests("dev")
    selection=choices()
    arms=make_arms(selection)
    f=CAL/"matched"
    assert not (f/"complete.json").exists()
    report=[]
    baseline=[]
    from stream_base import vote,permutation,matrices
    scores={}
    for t in TASKS:
        z=panel(t,"cal",arms)
        print(utc(),t,"mechanics passed",len(z["ids"]),flush=True)
        y=labels(t,"cal")
        k=z["p"].shape[-1]
        m=vote(z["pred"][list(arms).index("regular")],k)
        f,kap,ba,acc=matrices(y,m[None],k,np.ones((1,len(y))))[0,0]
        role=permutation(y,m,k)
        if t in qualified():assert role["role"]=="informative"
        baseline.append(dict(task=t,n=len(y),vote_f1=f,kappa=kap,balanced_accuracy=ba,accuracy=acc,
            used_for_calibration=t in qualified(),**role))
        if t not in qualified():continue
        scores[t]=[]
        for j,k in enumerate(arms):
            p=z["p"][j]
            pred=z["pred"][j]
            s=vector(y,p,pred).mean(0)
            scores[t].append(s)
            report.append(dict(task=t,arm=k,f1=s[0],auroc=s[4],brier=s[5],
                read=int(np.count_nonzero(z["docs"][j]!="")),changed=int((p!=z["p"][0]).any(axis=(0,2)).sum())))
    avg=np.mean(list(scores.values()),axis=0)
    for name,x in selection.items():
        s=avg[list(arms).index(name)]
        np.testing.assert_allclose([s[0],s[4],s[5]],[x["f1"],x["auc"],x["brier"]],atol=1e-10)
    overall=[dict(arm=name,f1=s[0],auroc=s[4],brier=s[5]) for name,s in zip(arms,avg,strict=True)]
    f=CAL/"matched"
    files={"tasks.csv":table(f/"tasks.csv",report),"mean.csv":table(f/"mean.csv",overall),
        "baseline.csv":table(f/"baseline.csv",baseline)}
    publish(f/"complete.json",dict(files=files,tasks=qualified(),arms=arms,queries=signed,
             source=sha(Path(__file__)),utc=utc(),seconds=monotonic()-start,review=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=("dev","register","freeze","verify"))
    args=parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    with (OUT/"freezing.lock").open("a+") as h:
        flock(h,LOCK_EX|LOCK_NB)
        if args.stage=="dev":dev()
        if args.stage=="register":print(register()["selected"])
        if args.stage=="freeze":freeze()
        if args.stage=="verify":print("verified",sum(len(v["ids"]) for v in checked().values()))
