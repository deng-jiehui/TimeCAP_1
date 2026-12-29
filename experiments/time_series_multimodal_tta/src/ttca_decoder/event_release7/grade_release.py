"""One descriptive assessment on previously used calibration dates. Exact label-range reader."""
from protocol_release import *
from scores import correct_test
from zipfile import ZipFile
from requests9 import requests
import evaluate_free as ev

D=SUMMARY.parent


def interval(t):
    assert PANEL.exists() and not SUMMARY.exists()
    a=previous_parts(t)[1]
    assert a.start>parts(t)[2][-1] and a.stop<previous_parts(t)[2][0]
    path=baseline.get_input(t)
    with ZipFile(path) as archive,archive.open("train_y.npy") as stream:
        assert np.lib.format.read_magic(stream)==(1,0)
        shape,order,dtype=np.lib.format.read_array_header_1_0(stream)
        assert not dtype.hasobject and int(np.prod(shape[1:]))==1 and shape[0]>=a.stop
        start=stream.tell()
        stream.seek(start+a.start*dtype.itemsize)
        raw=stream.read(len(a)*dtype.itemsize)
        assert stream.tell()==start+a.stop*dtype.itemsize
    y=np.frombuffer(raw,dtype=dtype).astype(int)
    assert y.shape==(len(a),) and np.isin(y,np.arange(len(SPEC[t]["classes"]))).all()
    return y


def audit(t,z,y,out):
    n=len(y)
    p,pred,docs=z["p"],z["pred"],z["docs"]
    tr=read(PANEL.parent/(t+".json"))["records"]
    assert [r["id"] for r in tr]==z["ids"].tolist()
    available=requests(t,"later")
    stats=Counter(v["status"] for v in available.values())
    assert stats["search"]+stats["stop"]+stats["invalid"]==n
    selected=np.array([r["replace"] for r in tr])
    calls=np.array([r["ask"] for r in tr])
    different=np.array([r["different"] for r in tr])
    a,b,c=[ARMS.index(m)for m in ("agent","automatic","selective")]
    out["calls"].append(dict(task=t,n=n,unique=len({r["query"] for r in available.values() if r["query"]}),
            generated=len(available),missing=n-len(available),stop=stats["stop"],invalid=stats["invalid"],
            valid=stats["search"],eligible=sum(r["eligible"] for r in tr),
            would_ask=int(calls.sum()),different_docs=int(different.sum()),same_after_ask=int((calls&~different).sum()),
            would_replace=int(selected.sum()),would_keep=int((~selected).sum())))
    assert (p[c][:,~selected]==p[b][:,~selected]).all() and (p[c][:,selected]==p[a][:,selected]).all()
    assert np.array_equal(selected,docs[c]!=docs[b])
    v=np.stack([vote(q,p.shape[-1]) for q in pred])
    for j,name in enumerate(ARMS):
        ref=ARMS.index("regular_balanced" if name.endswith("_balanced") else "regular")
        changed=(p[j]!=p[ref]).any(axis=(0,2))
        seen=docs[j]!=""
        assert (changed<=seen).all()
        ids=np.flatnonzero(seen)
        kind=z["mode"][j]
        extra=np.array([page(uid)["source"] in EXTENSIONS if uid else False for uid in docs[j]])
        out["audit"].append(dict(arm=name,task=t,n=n,missing=0,read=int(seen.sum()),no_read=int((~seen).sum()),
             new_sources=int(extra.sum()),numeric=int((kind=="numeric").sum()),prose=int((kind=="prose").sum()),
             change=int(changed.sum()),read_no_change=int((seen&~changed).sum()),exact_fallback=int((~changed).sum()),
             seed_changes=int((pred[j]!=pred[ref]).sum()),vote_changes=int((v[j]!=v[ref]).sum()),
             **correct_test(v[j]==y,v[ref]==y)))
        if name not in ("regular","regular_balanced"):
            for k in ids:
                d=page(docs[j,k])
                assert d["ts"]<=int(z["times"][k])
                out["reads"].append(dict(task=t,arm=name,id=z["ids"][k],uid=d["uid"],source=d["source"],
                    kind=d["kind"],readout=kind[k],time=d["ts"],cutoff=z["times"][k],changed=changed[k],
                    vote=v[j,k],prior=v[ref,k],corrected=int(v[j,k]==y[k])-int(v[ref,k]==y[k])))
    for left,right in COMPARE:
        j,k=ARMS.index(left),ARMS.index(right)
        out["changes"].append(dict(task=t,left=left,right=right,n=n,
            documents=int((docs[j]!=docs[k]).sum()),probability=int((p[j]!=p[k]).any(axis=(0,2)).sum()),
            seed_decisions=int((pred[j]!=pred[k]).sum()),vote=int((v[j]!=v[k]).sum()),
            **correct_test(v[j]==y,v[k]==y)))
    for j,entry in enumerate(tr):
        out["matched"].append(dict(**entry,date=z["dates"][j],n_arms=len(ARMS),
                **{"vote_"+key:int(v[k,j]) for k,key in enumerate(ARMS)}))


def aggregate(out,bank,y,reps):
    with patch.multiple(ev,ARMS=tuple(ARMS),PRIMARY=MAIN,PAIRS=COMPARE,VARIANTS=("fixed",)):
        ev.aggregate(out,bank,y,reps)
    assert sum(r["primary"] for r in out["paired"])==len(MAIN)


def validate():
    record=read(SUMMARY)
    assert record["config"]==sha(FROZEN) and record["panel"]==sha(PANEL)
    assert record["previous"]==previous() and record["n"]==LATER and record["missing"]==0
    for k,v in record["files"].items():assert sha(D/k)==v
    return record


def assess():
    if SUMMARY.exists():return validate()
    assert FROZEN.exists() and PANEL.exists() and read(PANEL)["target_answers"]==False
    bank=verify_bank()
    pool()
    start=monotonic()
    out=defaultdict(list)
    y={t:interval(t) for t in TASKS}
    for t in TASKS:audit(t,bank[t],y[t],out)
    assert len({(r["task"],r["id"]) for r in out["matched"]})==LATER
    aggregate(out,bank,y,REPS)
    files={key+".csv":table(D/(key+".csv"),vals) for key,vals in out.items()}
    publish(SUMMARY,dict(files=files,config=sha(FROZEN),panel=sha(PANEL),previous=previous(),
        n=LATER,arms=len(ARMS),pairs=len(COMPARE),missing=0,seed=SEED,seeds=SEEDS,
        seconds=monotonic()-start,utc=utc(),period=SPLIT,
        caution="Old calibration dates used for a descriptive stress test only. Never paper test or new external period."))
    return validate()


def rehearsal():
    assert not FROZEN.exists()
    activate()
    actual=base_scores()[0]
    bank,truth={},{}
    for t in TASKS:
        data,rows=predictions(t,"cal",actual)
        ix=locations(t,"cal")
        assert len(rows)==len(ix)
        bank[t]=data
        truth[t]=np.arange(len(ix))%data["p"].shape[-1]
        if t==TASKS[-1]:truth[t][:]=0
        # Validate only the array layout; no held outcomes here.
        with ZipFile(baseline.get_input(t)) as arch,arch.open("train_y.npy") as stream:
            assert np.lib.format.read_magic(stream)==(1,0)
            shape,_,dtype=np.lib.format.read_array_header_1_0(stream)
            assert np.prod(shape[1:])==1 and not dtype.hasobject
    out=defaultdict(list)
    aggregate(out,bank,truth,41)
    print("passed",len(out["paired"]),"synthetic contrasts",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("simulate","assess","verify"))
    a=p.parse_args()
    with (RUN/"grade.lock").open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        if a.mode=="simulate":rehearsal()
        elif a.mode=="assess":print("completed",assess()["n"])
        else:print("verified",validate()["n"])
