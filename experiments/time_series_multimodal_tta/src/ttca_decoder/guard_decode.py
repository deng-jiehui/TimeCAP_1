"""Calibrate once on the middle segment. Seal before reading replay outcomes."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax
import ground_data as gd
from ground_reader import metadata,publish
from ground_score import evaluate
from ground_finish import holm

SOURCE=gd.AREA/"runs_timecap_ttca/timecap_eventcap_d32_lr-1e3_bs-64_ep10_k5_s2022-26_gateway_v4flash"


def choose(p,v,y,grid,mode):
    winner=p.argmax(2)
    vote=v.argmax(2)
    gap=p.max(2)-(p*v).sum(2)
    k=p.shape[-1]
    base=vote[:,:len(y)]
    options=[]
    for t in grid:
        if mode=="blend":
            a=((1-t)*p+t*v).argmax(2)
        else:
            a=np.where(gap>t,winner,vote)
        pred=a[:,:len(y)]
        gain=((pred==y)*1.-(base==y)).mean(0)
        std=gain.std(ddof=1)*len(y)**.5
        flips=int((pred!=base).sum())
        # With equal seed counts, net > SE iff S > 0 and S² > sum(daily²).
        daily=((pred==y).astype(np.int64)-(base==y)).sum(0)
        total=int(daily.sum())
        allow=mode!="guard" or not flips or (total>0 and total**2>int(daily@daily))
        f=np.mean([gd.metrics(y,r,k)["macro_f1"] for r in pred])
        options.append(dict(t=t,f1=float(f),changes=flips,net=float(gain.sum()),se=float(std),
                            eligible=bool(allow)))
    best=max((o for o in options if o["eligible"]),key=lambda o:(o["f1"],-o["changes"],o["t"]))
    t=best["t"]
    a=((1-t)*p+t*v).argmax(2) if mode=="blend" else np.where(gap>t,winner,vote)
    return a,dict(selected=best,curve=options)


def archive_path(out):
    if out.name.endswith("_exact") and (out.parent/"scores/receipt.json").exists():
        return out.parent/"scores"
    return SOURCE/"scores"


def freeze(out):
    plan=gd.read(out/"plan.json")
    assert plan["source"]==gd.sha(SOURCE/"lock.json")
    assert plan["code"]==gd.sha(gd.HERE/"residual_guard.py")
    folder=out/"blind"
    folder.mkdir()
    for ds in gd.DS:
        start=monotonic()
        meta=gd.read(out/ds/"done.json")
        assert meta["plan"]==gd.sha(out/"plan.json") and meta["arrays"]==gd.sha(out/ds/"pred.npz")
        with np.load(out/ds/"pred.npz") as f:
            a=dict(f)
        y,ids,dates=[a.pop(n) for n in ("cal_y","ids","dates")]
        n=len(y)
        v=a["llm"]
        k=meta["k"]
        pred={name:s.argmax(2) for name,s in a.items()}
        curves={}
        for name,src in [("guard","full"),("blend","full"),("unguarded","full"),
                         ("lrguard","lr"),("oldguard","oldnum")]+[
                         ("guard_"+arm,arm) for arm in plan["arms"] if arm!="full"]:
            mode={"blend":"blend","unguarded":"free"}.get(name,"guard")
            pred[name],curves[name]=choose(softmax(a[src],axis=2),v,y,plan["grid"],mode)
        cal={name:[gd.metrics(y,q[:n],k) for q in p] for name,p in pred.items()}
        assert all(p.shape==(3,n+len(ids)) for p in pred.values())
        for pair in plan["primary"]+plan["extra"]:
            assert set(pair)<=pred.keys()
        publish(folder/(ds+".npz"),lambda stream:np.savez_compressed(stream,ids=ids,dates=dates,
                **{key:r[:,n:] for key,r in pred.items()}))
        metadata(folder/(ds+".json"),dict(curves=curves,cal=cal,k=k,seconds=monotonic()-start))
        print(ds,curves["guard"]["selected"],flush=True)
    metadata(out/"lock.json",dict(plan=gd.sha(out/"plan.json"),code=gd.sha(__file__),
        files={p.name:gd.sha(p) for p in folder.iterdir()},archive=gd.sha(archive_path(out)/"receipt.json"),
        blocks=gd.read(SOURCE/"lock.json")["blocks"],
        test="exact McNemar using majority of three class decisions, ties use first seed"))


def majority(p,k):
    counts=np.eye(k)[p].sum(0)
    return (counts+np.eye(k)[p[0]]*.1).argmax(1)


def score(out):
    start=monotonic()
    lock=gd.read(out/"lock.json")
    assert lock["plan"]==gd.sha(out/"plan.json") and lock["code"]==gd.sha(__file__)
    plan=gd.read(out/"plan.json")
    for name,h in lock["files"].items():
        assert gd.sha(out/"blind"/name)==h
    archive=archive_path(out)
    assert gd.sha(archive/"receipt.json")==lock["archive"]
    receipt=gd.read(archive/"receipt.json")
    dest=out/"scores"
    dest.mkdir()
    tasks,main={},{}
    for ds in gd.DS:
        path=archive/(ds+".npz")
        assert gd.sha(path)==receipt[path.name]
        with np.load(out/"blind"/path.name) as f,np.load(path) as src:
            pred=dict(f)
            ids=pred.pop("ids")
            np.testing.assert_array_equal(ids,src["ids"])
            y=src["y"]
        k=gd.read(out/"blind"/(ds+".json"))["k"]
        tasks[ds]=dict(y=y,dates=pred.pop("dates"),pred=pred,n_classes=k)
        main[ds]={name:majority(p,k) for name,p in pred.items()}
        publish(dest/path.name,lambda stream:np.savez_compressed(stream,ids=ids,y=y,**main[ds]))
    pairs=list(map(tuple,plan["primary"]+plan["extra"]))
    result=evaluate(tasks,pairs,lock["blocks"],reps=plan["bootstrap"],seed=plan["seed"],
                    seeds=plan["seeds"],primary=main)
    holm(result,plan["primary"])
    result.update(seconds=monotonic()-start,lock=gd.sha(out/"lock.json"))
    metadata(dest/"results.json",result)
    metadata(dest/"receipt.json",{f.name:gd.sha(f) for f in dest.iterdir()})
    print('scored',result["seconds"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=["freeze","score"],required=True)
    a=p.parse_args()
    globals()[a.stage](a.out)
