"""Adjudicate without outcomes, calibrate on a separate prefix and seal every arm before scoring."""
from time import monotonic
import numpy as np
from free_config import FREEZE,LOCK,SCORE,OUT,PREFLIGHT,TASKS,SEEDS,SPEC,save_npz,publish,sha,read,utc
from archive_search import ARMS,prepare,catalog
from admission import GRID,revise,step,strength
from execute_free import check_task,verify,READY,requests_for
from check_free import verify_lock,untouched
from baseline import load,truth
from check_base import stats
from scores import table

CALIB=OUT/"calibration/choice.json"
DEST=FREEZE.parent
VARIANTS=("fixed","calibrated")


def inputs(t,cat):
    z=load(t)
    n=len(z["ids"])
    k=z["p"].shape[-1]
    actual=check_task(t)["rows"]
    raw=prepare(t,cat)
    # Replay only the local sorting/dedup rules. No inference and no new search actions.
    check,prompts=requests_for(t,raw,cat,[r["follow"] for r in actual])
    del prompts
    c=len(ARMS)
    docs=np.full((c,n,2),-1,dtype=np.int32)
    gap=np.zeros_like(docs,dtype=float)
    magnitude=np.zeros_like(gap)
    direction=np.full_like(docs,-1)
    reason=np.full(docs.shape,"missing",dtype="U20")
    gain=np.zeros((c,n,k),dtype=float)
    for i,(row,expected) in enumerate(zip(actual,check,strict=True)):
        assert {a:v for a,v in row.items() if a!="readings"}=={a:v for a,v in expected.items() if a!="readings"}
        assert row["readings"].keys()==expected["readings"].keys()
        for key,data in row["readings"].items():
            assert {a:v for a,v in data.items() if a!="logits"}==expected["readings"][key]
        for a,name in enumerate(ARMS):
            kind="headline" if name=="headlines" else "full"
            observations=[]
            for j,d in enumerate(row["arms"][name]):
                docs[a,i,j]=d
                if d<0:
                    observations.append(None)
                    continue
                item=cat.docs[d]
                h=(int(z["times"][i])-item["ts"])/3600
                values=row["readings"][f"{kind}:{d}"]["logits"]
                assessment=strength(values,k,h,item["observed_only"])
                _,direction[a,i,j],gap[a,i,j],magnitude[a,i,j]=assessment
                observations.append(assessment)
            gain[a,i],reason[a,i]=step(k,observations)
    assert np.all((docs<0)==(reason=="missing"))
    np.testing.assert_array_equal(docs[ARMS.index("agent")],docs[ARMS.index("headlines")])
    np.testing.assert_array_equal((docs[ARMS.index("agent")]>=0).sum(1),
                                  (docs[ARMS.index("auto_equal")]>=0).sum(1))
    return dict(z=z,docs=docs,gap=gap,magnitude=magnitude,direction=direction,reason=reason,gain=gain)


def variants(x,scale,phase):
    z=x["z"]
    m=z["phase"]==phase
    p=z["p"][:,m]
    changes=[revise(p,z["off"][:,m],z["slope"][:,m],gain[m],scale) for gain in x["gain"]]
    post=np.stack([v[0] for v in changes])
    pred=np.stack([v[1] for v in changes])
    np.testing.assert_array_equal(post[0],p)
    np.testing.assert_array_equal(pred[0],z["pred"][:,m])
    return post,pred


def choose(inputs):
    if CALIB.exists():
        d=read(CALIB)
        assert d["lock"]==sha(LOCK) and d["runs"]==sha(READY)
        assert d["audit"]==sha(CALIB.parent/"metrics.csv")
        return d["scale"]
    roles=read(PREFLIGHT)["roles"]
    # Only informative tasks enter selection. Every other task remains in the final audit.
    eligible=[t for t in TASKS if roles[t]=="informative"]
    rows=[]
    for t in TASKS:
        y=truth(t,"cal")
        for scale in GRID:
            p,act=variants(inputs[t],scale,"cal")
            for a,arm in enumerate(ARMS):
                est=stats(y,act[a],p[a]).mean(0)
                rows.append(dict(task=t,n=len(y),scale=scale,arm=arm,role=roles[t],
                         included=t in eligible and arm in ("auto","agent"),f1=est[0],
                         kappa=est[1],ba=est[2],auroc=est[4] if np.isfinite(est[4]) else None))
    profile=[]
    for scale in GRID:
        scores=[r for r in rows if r["scale"]==scale and r["included"]]
        assert len(scores)==2*len(eligible)
        f1=float(np.mean([r["f1"] for r in scores]))
        auc=float(np.mean([r["auroc"] for r in scores]))
        profile.append(dict(scale=scale,f1=f1,auroc=auc,objective=(f1+auc)/2))
    winner=max(profile,key=lambda q:(q["objective"],-q["scale"]))
    audit=table(CALIB.parent/"metrics.csv",rows)
    publish(CALIB,dict(scale=winner["scale"],profile=profile,eligible=eligible,audit=audit,
                       lock=sha(LOCK),runs=sha(READY),n=375,utc=utc(),review_labels=False))
    return winner["scale"]


def freeze():
    verify_lock()
    verify()
    if FREEZE.exists():
        return checked()
    assert not SCORE.exists()
    start=monotonic()
    cat=catalog()
    data={t:inputs(t,cat) for t in TASKS}
    scale=choose(data)
    receipts={}
    ids=set()
    for t,x in data.items():
        z=x["z"]
        m=z["phase"]=="review"
        fixed,fp=variants(x,1.,"review")
        tuned,tp=variants(x,scale,"review")
        ids.update(map(str,z["ids"][m]))
        other={key:value[:,m] for key,value in x.items() if key!="z"}
        f=DEST/(t+".npz")
        receipts[t]=save_npz(f,ids=z["ids"][m],dates=z["dates"][m],times=z["times"][m],end=z["end"][m],
                        seeds=SEEDS,arms=ARMS,variants=VARIANTS,scales=np.array([1.,scale]),
                        p=np.stack([fixed,tuned]),pred=np.stack([fp,tp]),**other)
    assert len(ids)==382
    publish(FREEZE,dict(n=len(ids),methods=list(ARMS),variants=list(VARIANTS),preflight=sha(PREFLIGHT),
               files=receipts,search=sha(READY),lock=sha(LOCK),choice=sha(CALIB),utc=utc(),
               seconds=monotonic()-start,review_labels=False,endpoint_access=False,prior=untouched()))
    print(utc(),"frozen",len(ids),sha(FREEZE),"secondary scale",scale,flush=True)
    return checked()


def checked():
    f=read(FREEZE)
    assert f["n"]==382 and f["preflight"]==sha(PREFLIGHT) and f["lock"]==sha(LOCK)
    assert f["search"]==sha(READY) and f["choice"]==sha(CALIB) and f["prior"]==untouched()
    assert read(CALIB)["audit"]==sha(CALIB.parent/"metrics.csv")
    bank={}
    for t in TASKS:
        path=DEST/(t+".npz")
        assert sha(path)==f["files"][t]
        with np.load(path,allow_pickle=False) as obj:
            z=dict(obj)
        assert tuple(z["arms"])==ARMS and tuple(z["variants"])==VARIANTS and tuple(z["seeds"])==SEEDS
        assert z["p"].shape==(2,len(ARMS),3,len(z["ids"]),len(SPEC[t]["classes"]))
        assert z["pred"].shape==z["p"].shape[:-1]
        assert np.isfinite(z["p"]).all() and np.all(z["p"]>0)
        np.testing.assert_allclose(z["p"].sum(-1),1.,rtol=0.,atol=1.e-10)
        old=load(t)
        mask=old["phase"]=="review"
        for attr in ("ids","dates","times","end"):
            np.testing.assert_array_equal(z[attr],old[attr][mask])
        for variant in range(2):
            np.testing.assert_array_equal(z["p"][variant,0],old["p"][:,mask])
            np.testing.assert_array_equal(z["pred"][variant,0],old["pred"][:,mask])
        bank[t]=z
    assert sum(len(z["ids"]) for z in bank.values())==382
    return bank
