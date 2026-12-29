"""Label-free route, evidence and background integrity checks on completed predictions."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic
import re
import numpy as np
from study_config import RUN,SPEC,TOTAL,SEEDS,sha,read,publish,utc
from scores import table
from supplement import combined,LOCATION
from trajectories import load
from matched import volume


def documents(slots,action,i):
    left,right=((0,None),(0,1),(0,2),(3,4),(None,None))[action]
    return tuple(int(slots[i,j]) for j in (left,right) if j is not None and slots[i,j]>=0)


def same(a,b):
    return frozenset(a)==frozenset(b)


def summarize(stage,t,z,docs):
    paths=load(stage,t)
    slots=paths["slots"]
    plans=dict(zip(z["action_arms"],z["actions"],strict=True))
    actions=plans["main"]
    n=len(slots)
    groups=dict(zip(z["arms"],z["pred"],strict=True))
    dist=dict(zip(z["arms"],z["p"],strict=True))
    states=load(stage,t,"states")
    assert n==len(z["dates"]) and np.all(z["dates"][1:]>z["dates"][:-1])
    assert np.all(np.diff(z["times"])>=0)
    answer=read(RUN/stage/"ask"/(t+".json"))
    assert all((q is None)==(status=="empty") for q,status in zip(answer["answers"],paths["status"],strict=True))
    qformat=paths["commands"][paths["status"]=="format",0]
    fields=read(RUN/stage/"contrast"/(t+".json"))["counts"]
    recipe=read(RUN/stage/"background"/(t+".json"))["choice"]
    assert recipe==read(RUN/"cal/background"/(t+".json"))["choice"]
    diff=frozenset(recipe["learned"])!=frozenset(recipe["two_control"])
    if not diff:
        np.testing.assert_array_equal(dist["discovered"],dist["control"])
    if not read(RUN/"policy/rules"/(t+".json"))["validation"]["approved"]:
        np.testing.assert_array_equal(dist["main"],dist["no_rule"])
    base=dist["discovered"]
    qual=read(LOCATION/stage/(t+".json"))["stats"]["guard"]
    rows=[]
    for j,seed in enumerate(SEEDS):
        chosen=[documents(slots,r,i) for i,r in enumerate(actions[j])]
        auto=[documents(slots,r,i) for i,r in enumerate(plans["automatic"][j])]
        masked=[documents(slots,r,i) for i,r in enumerate(plans["blind"][j])]
        reference=[documents(slots,r,i) for i,r in enumerate(plans["raw"][j])]
        count=np.array(list(map(len,chosen)))
        np.testing.assert_array_equal(count,volume(slots,actions)[j])
        for i,group in enumerate(chosen):
            assert len(group)<=2 and len(set(group))==len(group)
            assert all(0<int(z["times"][i])-docs[u]["ts"]<=336*3600 for u in group)
        matched=[a[:len(c)] for a,c in zip(auto,chosen,strict=True)]
        np.testing.assert_array_equal([len(x) for x in matched],count)
        status=paths["status"]
        neutral=np.argmax(states["evidence"],axis=2)==base.shape[-1]
        def cover(i,v):
            return any(not neutral[i,int(np.flatnonzero(slots[i]==r)[0])] for r in v)
        nonempty=count>0
        supported=np.array([cover(i,d) for i,d in enumerate(chosen)])
        assert supported.sum()==qual["directional"][j]
        np.testing.assert_array_equal(dist["guard"][j,~supported],base[j,~supported])
        np.testing.assert_array_equal(dist["main"][j,~nonempty],base[j,~nonempty])
        def change(arm,b):
            return int(np.sum(groups[arm][j]!=groups[b][j]))
        def diff_docs(other):
            return sum(not same(x,y) for x,y in zip(chosen,other,strict=True))
        def cost(pieces):
            return sum(len(docs[u]["text"].split()) for group in pieces for u in group)
        rows.append(dict(task=t,seed=seed,n=n,unique_ids=len(set(z["ids"])),tied_cutoffs=int(sum(np.diff(z["times"])==0)),
            returned=int(nonempty.sum()),empty_active=int(sum(~nonempty)),query_with_units=sum(
                bool(re.search(r"\b\d+h\b",r,re.I)) for r in qformat),
            no_event_fields=fields["discovered"]["fallback"],same_background=int(not diff),
            active_format=int(sum((status=="format")&(actions[j]<3))),
            active_failed=int(sum(np.isin(status,["miss","scope","format"])&(actions[j]<3))),
            target=int(sum(actions[j]<3)),broad=int(sum(actions[j]==3)),decline=int(sum(actions[j]==4)),
            docs=int(count.sum()),words=cost(chosen),auto_docs=sum(map(len,auto)),auto_words=cost(auto),
            matched_words=cost(matched),different_auto=diff_docs(auto),different_matched=diff_docs(matched),
            different_masked=diff_docs(masked),different_raw=diff_docs(reference),
            different_auto_prediction=change("main","automatic"),different_blind_prediction=change("main","blind"),
            different_raw_prediction=change("main","raw"),different_base_prediction=change("main","discovered"),
            raw_vs_auto=change("raw","automatic"),guard_vs_auto=change("guard","guard_auto"),
            guard_vs_blind=change("guard","guard_blind"),guard_vs_base=change("guard","discovered"),
            supported=int(sum(supported)),neutral_only=int(sum(nonempty&~supported)),
            guard_accepted=qual["accepted"][j],guard_changed=qual["changed"][j]))
    return rows


def run(stage):
    start=monotonic()
    dest=LOCATION/stage
    done=dest/"execution.json"
    if done.exists():
        assert read(done)["data"]==sha(dest/"execution.csv")
        return
    bank=combined(stage)
    docs=read(RUN/"index/docs.json")
    rows=[]
    for t,z in bank.items():
        rows.extend(summarize(stage,t,z,docs))
    avg={field:float(sum(r[field] for r in rows)/len(SEEDS)) for field in rows[0] if field not in ["task","seed"]}
    assert avg["n"]==TOTAL[stage]==avg["unique_ids"]
    fp=table(dest/"execution.csv",rows)
    publish(done,dict(stage=stage,data=fp,mean=avg,code=sha(Path(__file__)),seconds=monotonic()-start,
            utc=utc(),original=sha(RUN/stage/"predictions/frozen.json"),extended=sha(dest/"frozen.json")))
    print(avg)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("stage",choices=["cal","paper"])
    run(ap.parse_args().stage)
