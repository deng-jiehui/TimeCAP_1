"""Freeze all methods, count actual decisions, and verify official ID order without target access."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np
from study_config import RUN, ROOT, HIST, SPEC, SEEDS, TOTAL, sha, read, digest, utc, publish
from check_base import receipt
from tune_policy import check_lock
from policy_eval import export,ARMS,PRIMARY,EXTRA
from trajectories import load
from matched import volume
from scores import table
from paper_common import history,SIZES

PRIOR=ROOT/"timecap_mass_c0.1_h64_s2022-26"


def native_order(bank):
    order={}
    for t in SPEC:
        with history(t) as h:
            ix=h["index_order"].astype(int)
        np.testing.assert_array_equal(np.sort(ix),np.arange(SIZES[t]))
        with np.load(PRIOR/"blind/author"/(t+".npz"),allow_pickle=False) as native:
            np.testing.assert_array_equal(native["ids"][ix],bank[t]["ids"])
            np.testing.assert_array_equal(native["dates"][ix],bank[t]["dates"])
        order[t]=ix
    return order


def verify_bank(stage):
    plans=check_lock()
    bank={}
    clocks=read(RUN/"index/views.json")
    for t in SPEC:
        folder=RUN/stage/"predictions"
        note=read(folder/(t+".json"))
        assert note["params"]==plans["params"][t] and note["lock"]==sha(RUN/"lock.json")
        for kind,fp in note["parents"].items():
            parent="policy" if kind in ("heads","rules") else stage
            f=RUN/parent/kind/(t+".json")
            assert fp==sha(f)
            if "data" in read(f):
                assert sha(f.with_suffix(".npz"))==read(f)["data"]
        z=load(stage,t,"predictions")
        assert tuple(z["arms"])==ARMS and tuple(z["seeds"])==SEEDS
        n=len(z["ids"])
        k=len(SPEC[t]["classes"])
        assert z["p"].shape==(len(ARMS),len(SEEDS),n,k) and z["pred"].shape==z["p"].shape[:-1]
        assert np.isin(z["pred"],np.arange(k)).all() and (z["p"]>=0).all()
        np.testing.assert_allclose(z["p"].sum(-1),1,rtol=0,atol=1.e-10)
        # Distinct target dates may share a conservative external-data cutoff
        # when the publication clock is delayed. Require exact archived clocks.
        assert len(set(z["ids"]))==n and np.all(z["dates"][1:]>z["dates"][:-1])
        np.testing.assert_array_equal(z["times"],clocks[stage+"/"+t]["times"])
        assert np.all(np.diff(z["times"])>=0) and np.all(z["times"]>0)
        end=z["dates"].astype("datetime64[D]").astype(np.int64)*86400
        assert np.all((end>=z["times"]) & (end-z["times"]<=7*86400))
        with receipt(stage,t) as src:
            for key in ("ids","dates","times"):
                np.testing.assert_array_equal(z[key],src[key])
        for key,alias in (("serve",note["params"]["serve"]),("chosen_base",note["params"]["background"])):
            for field in ("p","pred"):
                np.testing.assert_array_equal(z[field][ARMS.index(key)],z[field][ARMS.index(alias)])
        bank[t]=z
    ids=[i for q in bank.values() for i in q["ids"]]
    assert len(ids)==len(set(ids))==TOTAL[stage]
    if stage=="paper":
        native_order(bank)
    return bank


def record(stage,t,z,docs):
    a=load(stage,t)
    b=load(stage,t,"branches")
    np.testing.assert_array_equal(a["ids"],z["ids"])
    np.testing.assert_array_equal(b["slots"],a["slots"])
    pos=a["slots"]
    n=len(pos)
    for cut,ix in zip(z["times"],pos,strict=True):
        for j in ix:
            if j>=0:
                d=docs[j]
                assert 0<cut-d["ts"]<=336*3600 and len(d["text"].split())<=148
        for i,j in [(0,1),(0,2),(3,4)]:
            if ix[j]>=0:
                assert ix[i]>=0
                for name in ("uid","textsha"):
                    assert docs[ix[i]][name]!=docs[ix[j]][name]
    hits=(pos>=0).astype(int)
    costs=np.column_stack([b["calls"],np.zeros(n,int)])
    counts=Counter(a["status"])
    stats=dict(task=t,n=n,**{k:int(counts[k]) for k in ["empty","format","scope","stop","miss","hit"]},
         second_available=int(hits[:,1].sum()),distinct_follow=int((pos[:,1]!=pos[:,2]).sum()),
         broad_hits=int(hits[:,3].sum()),broad_second=int(hits[:,4].sum()))
    assert sum(counts.values())==n
    traces=[]
    ix={name:i for i,name in enumerate(z["action_arms"])}
    for method,routes in zip(z["action_arms"],z["actions"],strict=True):
        amt=volume(pos,routes)
        calls=costs[np.arange(n),routes]
        assert (calls<=2).all() and (amt<=calls).all()
        for j,(plan,seed) in enumerate(zip(routes,SEEDS,strict=True)):
            attempted=plan<3
            miss=attempted&np.isin(a["status"],["format","scope","miss"])
            p=z["p"][ARMS.index(method),j]
            base=z["p"][ARMS.index("discovered"),j]
            np.testing.assert_array_equal(p[amt[j]==0],base[amt[j]==0])
            changed_dist=np.max(np.abs(p-base),-1)>1e-12
            diff=z["pred"][ARMS.index(method),j]!=z["pred"][ARMS.index("discovered"),j]
            traces.append(dict(task=t,arm=method,seed=seed,n=n,
               no_call=int(sum(calls[j]==0)),requests=int(calls[j].sum()),documents=int(amt[j].sum()),
               no_document=int(sum(amt[j]==0)),one_document=int(sum(amt[j]==1)),two_documents=int(sum(amt[j]==2)),
               chose_stop=int(sum(plan==4)),target_plan=int(sum(attempted)),target_hit=int(sum(attempted&(pos[:,0]>=0))),
               target_stop=int(sum(attempted&(a["status"]=="stop"))),target_failed=int(sum(miss)),
               target_format=int(sum(attempted&(a["status"]=="format"))),
               target_scope=int(sum(attempted&(a["status"]=="scope"))),
               target_miss=int(sum(attempted&(a["status"]=="miss"))),
               chose_detail=int(sum(plan==1)),chose_challenge=int(sum(plan==2)),
               chose_broad=int(sum((plan==3)&(a["count"]>0))),
               change_from_raw=int(sum(plan!=z["actions"][ix["raw"],j])),
               different_from_blind=int(sum(plan!=z["actions"][ix["blind"],j])),
               same_prior=int(sum(~changed_dist)),changed_probability=int(sum(changed_dist)),
               changed_decision=int(sum(diff)),propagated_only=int(sum(diff&~changed_dist)),
               missing_prediction=int(sum(~np.isfinite(p).all(1)))))
    return stats,traces


def seal(stage):
    start=monotonic()
    dest=RUN/stage/"predictions"
    stamp=dest/"frozen.json"
    if stamp.exists():
        checked(stage)
        print("verified existing seal",sha(stamp))
        return
    plan=check_lock()
    files={t:export(stage,t,plan["params"][t]) for t in SPEC}
    bank=verify_bank(stage)
    order_hash=None
    if stage=="paper":
        order_hash=digest({t:ix.tolist() for t,ix in native_order(bank).items()})
    docs=read(RUN/"index/docs.json")
    stats,actions=[],[]
    for t,z in bank.items():
        counts,rows=record(stage,t,z,docs)
        stats.append(counts)
        actions.extend(rows)
    extra={k:table(dest/k,rows) for k,rows in [("coverage.csv",stats),("actions.csv",actions)]}
    proof=dict(files=files,reports=extra,stage=stage,arms=ARMS,seeds=SEEDS,targets=TOTAL[stage],
               order=order_hash,lock=sha(RUN/"lock.json"),utc=utc(),seconds=monotonic()-start,
               code=sha(Path(__file__)),labels_opened_by_seal=False)
    print(stage,"sealed",publish(stamp,proof),flush=True)


def checked(stage):
    d=RUN/stage/"predictions"
    note=read(d/"frozen.json")
    assert note["stage"]==stage and note["lock"]==sha(RUN/"lock.json")
    assert note["targets"]==TOTAL[stage] and tuple(note["arms"])==ARMS
    for t in SPEC:
        assert sha(d/(t+".json"))==note["files"][t]
    assert all(sha(d/f)==s for f,s in note["reports"].items())
    bank=verify_bank(stage)
    if stage=="paper":
        assert digest({t:ix.tolist() for t,ix in native_order(bank).items()})==note["order"]
    return bank


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["cal","paper"])
    seal(ap.parse_args().stage)
