"""One predeclared calibration pass per branch. All decisions are sealed before test scoring."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import ground_data as gd
from guard_decode import choose
from ground_reader import metadata,publish
from eventcap_report import table
from paper_tools_cache import ROOT
from paper_skill import PRIMARY,EXTRA,GRID
from paper_readers import folder
from paper_api import PARAM,URL

def shared(a):
    return np.repeat(a[None],3,axis=0)


def original(y,logits,v,eligible):
    scores=[]
    for lam in GRID if eligible else [.5]:
        result=((1-lam)*logits+lam*v).argmax(-1)
        scores.append(dict(w=lam,macro_f1=float(np.mean(
            [gd.metrics(y,p[:len(y)],v.shape[2])["macro_f1"] for p in result]))))
    w=max(scores,key=lambda r:r["macro_f1"])["w"]
    return ((1-w)*logits+w*v).argmax(-1),dict(weight=w,curve=scores)


def edit(p,base,t):
    best=p.argmax(-1)
    gap=p.max(-1)-np.take_along_axis(p,base[:,:,None],axis=-1)[:,:,0]
    return np.where(gap>t,best,base)


def default_scope(ds):
    return "local" if ds.startswith("weather") or ds=="finance_sp500" else "pooled"


def decide(ds,y,z,votes,m,eligible):
    k=z.shape[-1]
    vote=votes["llm"]
    v=np.eye(k)[vote]
    log={}
    pred=dict(**votes,encoder=z.argmax(-1))
    pred["original"],log["original"]=original(y,z,v,eligible)
    pred["equal_mix"]=(z+v).argmax(2)
    # Uniform arithmetic mean of the encoder, language and case probabilities.
    from scipy.special import softmax
    pred["naive"]=(v+shared(m["full_local"])+softmax(z,axis=2)).argmax(2)
    for key in ("domain","lr","compact","direct","event_only"):
        pred[key]=m[key].argmax(2)
    def guard(key,p):
        if eligible:
            result,stats=choose(p,v,y,GRID[1:],"guard")
        else:
            result=edit(p,vote,.2)
            stats=dict(selected=dict(t=.2),curve=[])
        log[key]=stats
        return result
    def select(arm):
        options={}
        keys=["pooled","local"]
        for scope in keys:
            key=arm+"_"+scope
            options[scope]=guard(key,shared(m[key]))
        def rank(key):
            r=log[arm+"_"+key]["selected"]
            return r["f1"],-r["changes"],r["t"]
        active=max(keys,key=rank) if eligible else default_scope(ds)
        return options,active,log[arm+"_"+active]["selected"]["t"]
    candidates,scope,t=select("full")
    def memory(arm):
        return shared(m[arm+"_"+scope])
    p=memory("full")
    pred.update(adaptive=candidates[scope],no_llm=p.argmax(-1),only_local=candidates["local"],
                only_all=candidates["pooled"],base_guard=edit(p,pred["original"],t),
                no_baseline_examples=edit(p,pred["single"],t),
                appended_guard=edit(p,pred["appended"],t),joint_guard=edit(p,pred["joint_reader"],t))
    for arm in ("manual","stale","no_events","early","no_transfer","no_history"):
        pred[arm]=edit(memory(arm),vote,t)
    for arm,key in (("no_events","recal_noevents"),("manual","recal_manual")):
        options,sc,margin=select(arm)
        log[key]=dict(scope=sc,t=margin)
        pred[key]=options[sc]
    for key in ("direct","lr"):
        pred[key+"_guard"]=guard(key,m[key])
    assert np.array_equal(pred["adaptive"],edit(p,vote,t))
    cal={key:[gd.metrics(y,a[:len(y)],k) for a in r] for key,r in pred.items()}
    assert all(r.shape==vote.shape and np.isin(r,np.arange(k)).all() for r in pred.values())
    assert all(a in pred and b in pred for a,b in PRIMARY+EXTRA)
    return pred,dict(scope=scope,t=t,eligible=eligible,calibration=cal,curves=log),p[0]


def read_voters(out,branch,ds,ids):
    votes={}
    hashes={}
    name=ds+".npz"
    for mode in ("votes","appended","reordered","joint_reader"):
        f=folder(out,branch,mode)/name
        meta=gd.read(f.with_suffix(".json"))
        assert gd.sha(f)==meta["sha256"] and meta["params"]==PARAM and meta["endpoint"]==URL
        if mode in ("votes","appended"):
            assert meta["source"]==gd.sha(out/branch/name)
        if mode!="votes":
            assert meta["sources"]["memory"]==gd.sha(out/"memory"/name)
        hashes[mode]=gd.sha(f)
        with np.load(f) as z:
            np.testing.assert_array_equal(ids,z["ids"])
            if mode=="votes":
                votes["single"]=shared(z["p3"])
                votes["llm"]=z["p4"]
            else:
                votes[mode]=z["p4"] if len(z["p4"])==3 else shared(z["p4"][0])
    return votes,hashes


def files(root):
    return {str(p.relative_to(root)):gd.sha(p) for p in sorted((root/"blind").iterdir())}


def freeze(out,branch):
    start=monotonic()
    root=out if branch=="encoder" else out/"bert_run"
    plan=gd.read(root/"protocol.json")
    assert plan["code"]==gd.sha(gd.HERE/"paper_skill.py")
    assert plan["grid"]==GRID and gd.sha(root/"skill.csv")==plan["skill"]
    assert list(map(tuple,plan["primary"]))==PRIMARY and list(map(tuple,plan["extra"]))==EXTRA
    dest=root/"blind"
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for ds,info in plan["tasks"].items():
        tick=monotonic()
        path=dest/(ds+".npz")
        if not path.with_suffix(".json").exists():
            src=out/branch/path.name
            assert gd.sha(src)==info["encoder"]
            with np.load(src) as f:
                ids=f["ids"][np.r_[f["val"],f["test"]]]
                dates=f["dates"][f["test"]]
                y=f["val_y"]
                z=f["logits"]
                time=f["dates"]
                valid=time[f["val"]]
                ix=np.flatnonzero((valid>max(time[f["tr"]]))&(valid<min(dates)))
                ix=ix[np.argsort(valid[ix])]
                assert len(ix)==(54 if ds=="healthcare_mortality" else len(y))
                rows_used=ids[ix].tolist()
            n=len(y)
            votes,hashes=read_voters(out,branch,ds,ids)
            assert hashes["votes"]==info["reader"]
            mem=out/"memory"/path.name
            assert gd.sha(mem)==gd.read(mem.with_suffix(".json"))["sha256"]
            with np.load(mem) as f:
                m=dict(f)
            np.testing.assert_array_equal(ids,m["ids"])
            # Keep original test rows and time-sort only the eligible calibration prefix.
            order=np.r_[ix,np.arange(n,len(ids))]
            z=z[:,order]
            votes={key:r[:,order] for key,r in votes.items()}
            for key,r in m.items():
                if key.endswith(("_local","_pooled")):
                    m[key]=r[order]
                elif key in ("direct","lr","compact","domain","event_only"):
                    m[key]=r[:,order]
            test_ids=ids[n:]
            n=len(ix)
            pred,meta,_=decide(ds,y[ix],z,votes,m,info["eligible"])
            meta.update(calibration_ids=rows_used)
            publish(path,lambda f:np.savez_compressed(f,ids=test_ids,dates=dates,
                **{key:r[:,n:] for key,r in pred.items()}))
            metadata(path.with_suffix(".json"),dict(dataset=ds,branch=branch,reader=hashes,sha256=gd.sha(path),
                memory=gd.sha(mem),seconds=monotonic()-tick,code=gd.sha(__file__),**meta))
            print(ds,meta["scope"],meta["t"],meta["curves"]["original"]["weight"],flush=True)
        meta=gd.read(path.with_suffix(".json"))
        assert meta["sha256"]==gd.sha(path) and meta["code"]==gd.sha(__file__)
        for key,seed_scores in meta["calibration"].items():
            rows.append(dict(dataset=ds,arm=key,macro_f1=np.mean([r["macro_f1"] for r in seed_scores]),
                kappa=np.mean([r["kappa"] for r in seed_scores]),ba=np.mean([r["balanced_accuracy"] for r in seed_scores]),
                scope=meta["scope"],margin=meta["t"],original_lambda=meta["curves"]["original"]["weight"],
                control=not info["eligible"]))
    table(root/"calibration.csv",rows)
    metadata(root/"lock.json",dict(files=files(root),protocol=gd.sha(root/"protocol.json"),branch=branch,
        calibration=gd.sha(root/"calibration.csv"),code=gd.sha(__file__),seconds=monotonic()-start))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT.parent)
    p.add_argument("--branch",choices=["encoder","bert"],default="encoder")
    args=p.parse_args()
    freeze(args.out,args.branch)
