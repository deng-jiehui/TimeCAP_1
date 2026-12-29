"""One invocation for both locked prediction banks. No test or earlier review label path."""
from window_forecasts import *
from scores import correct_test
import fact_scores as fs
import csv

WORK=SCORES.parent
SIM=RESULTS/"synthetic.json"
UNIQUE=RESULTS/"joint.lock"
FOCUS=("new_auto","given_auto","new_strong","given_strong","clock_default","clock_dynamic","agent_dynamic",
       "proof_default","check_auto","check_strong","agent_credit","proof_credit","auto_and_agent","two_auto")


def trace(out,t,z,y):
    docids=z["docs"]
    prob=z["p"]
    pred=z["pred"]
    decisions=np.stack([vote(act,prob.shape[-1]) for act in pred])
    ix=points(t,"cal")
    n=len(ix)
    v=view(t)
    added=set(extra()["store"])|set(addition()["docs"])
    for j,i in enumerate(ix):
        out["matched"].append(dict(task=t,id=z["ids"][j],date=z["dates"][j],assigned=len(ALL),
             **{"vote_"+a:int(decisions[k,j]) for k,a in enumerate(ALL)}))
    for k,name in enumerate(ALL):
        control=ALL.index("regular_balanced") if name.endswith("_balanced") else 0
        decision=decisions[k]
        read_=docids[k]!=""
        act=(prob[k]!=prob[0]).any((0,2))
        status=z["verdict"][k]
        accepted=status=="accepted"
        assert (act<=accepted).all() and (accepted<=read_).all()
        meter=[bool(key) and all_doc(key)["source"]==METER for key in docids[k]]
        prose=[bool(key) and readable(all_doc(key)) for key in docids[k]]
        fresh=[key in added for key in docids[k]]
        row=dict(task=t,arm=name,n=n,missing=0,read=int(read_.sum()),new_documents=sum(fresh),
                 meter=sum(meter),prose=sum(prose),no_read=int((~read_).sum()),
                 passage_ok=int(accepted.sum()),change=int(act.sum()),exact_fallback=int((~act).sum()),
                 rejected=int((read_&~accepted).sum()),read_no_change=int((read_&~act).sum()),
                 unsupported=int((status=="unsupported").sum()),outside=int((status=="outside").sum()),
                 no_credit=int((status=="no_credit").sum()),impossible=int((status=="impossible").sum()),
                 no_overlap=int((status=="no_overlap").sum()),vote_changes=int((decision!=decisions[control]).sum()),
                 seed_changes=int((pred[k]!=pred[control]).sum()),**correct_test(decision==y,decisions[control]==y))
        out["audit"].append(row)
        if name not in FOCUS:continue
        for j,i in enumerate(ix):
            q=query(t,"cal",i)
            key=docids[k,j]
            d=all_doc(key) if key else None
            used=int(d["level"][0]) if meter[j] else ""
            horizon=default(t,i)
            if d:assert d["ts"]<=int(v["times"][i])
            out["reads"].append(dict(task=t,id=z["ids"][j],date=z["dates"][j],arm=name,route=z["route"][k,j],
                 cutoff=int(v["times"][i]),end=int(v["end"][i]),source=d["source"] if d else "",
                 available=d["ts"] if d else "",uid=key,new=int(fresh[j]),verdict=status[j],
                 agent_query=q,query_source="rewrite" if phrase_at(t,"cal",i) else "first",
                 horizon=horizon,agent_hours=hours(q,horizon),meter_hours=used,
                 changed=int(act[j]),original=int(decisions[0,j]),vote=int(decision[j]),
                 prior=prob[0,:,j].mean(0).tolist(),posterior=prob[k,:,j].mean(0).tolist(),
                 corrected=int(decision[j]==y[j])-int(decisions[0,j]==y[j])))
    for left,right in PAIRS:
        a,b=ALL.index(left),ALL.index(right)
        out["changes"].append(dict(task=t,left=left,right=right,n=n,docs=int((docids[a]!=docids[b]).sum()),
               probability=int((prob[a]!=prob[b]).any((0,2)).sum()),seed_changes=int((pred[a]!=pred[b]).sum()),
               vote=int((decisions[a]!=decisions[b]).sum()),**correct_test(decisions[a]==y,decisions[b]==y)))


def stats(data,y,draws):
    out=defaultdict(list)
    for t,z in data.items():trace(out,t,z,y[t])
    assert len({(v["task"],v["id"]) for v in out["matched"]})==SIZES["cal"]
    with patch.multiple(fs,ARMS=ALL,MAIN=KEYS,COMPARE=PAIRS):fs.aggregate(out,data,y,draws)
    return out


def same(group,original):
    for t,z in group.items():
        for key in ("times","dates","ids"):np.testing.assert_array_equal(z[key],original[t][key])
        for arm in BASE:
            a,b=ALL.index(arm),parent.ARMS.index(arm)
            for key in ("p","docs","pred","verdict"):
                np.testing.assert_array_equal(z[key][a],original[t][key][b])


def challenge():
    assert not COMPLETE.exists() and not SCORES.exists()
    original=parent.verify()
    data=frozen()
    same(data,original)
    labels={t:np.arange(len(z["ids"]))%len(SPEC[t]["classes"]) for t,z in data.items()}
    labels[TASKS[-1]][:]=0
    results=stats(data,labels,41)
    for name,rows in results.items():assert all(list(row)==list(rows[0]) for row in rows)
    info=dict(plan=sha(LOCKED),main=sha(FORECAST),extra=sha(FROZEN),synthetic=True,
              lengths={k:len(v) for k,v in results.items()})
    if not SIM.exists():publish(SIM,info)
    assert read(SIM)==info
    print(info)


def verify():
    note=read(SCORES)
    assert note["plan"]==plans() and note["parent"]==sha(COMPLETE) and note["frozen"]==sha(FROZEN)
    assert note["n"]==fs.validate()["n"]==SIZES["cal"] and note["missing"]==0
    assert note["synthetic"]==sha(SIM)
    for f,expected in note["files"].items():assert sha(WORK/f)==expected
    def indexed(path):
        with path.open() as h:return {(a["task"],a["arm"]):a for a in csv.DictReader(h) if a["arm"] in BASE}
    u,v=indexed(WORK/"metrics.csv"),indexed(COMPLETE.parent/"metrics.csv")
    assert set(u)==set(v) and len(u)==len(BASE)*(len(TASKS)+2)
    for k in u:
        for name,value in u[k].items():
            if value!=v[k][name]:assert abs(float(value)-float(v[k][name]))<1.e-10
    return note


def assess():
    if SCORES.is_file():return verify()
    start=monotonic()
    assert not COMPLETE.exists() and SIM.exists()
    assert read(SIM)["plan"]==plans() and read(SIM)["main"]==sha(FORECAST) and read(SIM)["extra"]==sha(FROZEN)
    main=parent.verify()
    group=frozen()
    same(group,main)
    # The parent scorer is unchanged. Keep its seven label arrays only in memory for the simultaneous comparison.
    load_once=fs.labels
    y={}
    def once(t,phase):
        assert phase=="cal" and t in TASKS and t not in y
        y[t]=load_once(t,phase)
        return y[t]
    with patch.object(fs,"labels",once):fs.assess()
    assert len(y)==len(TASKS) and sum(map(len,y.values()))==SIZES["cal"]
    results=stats(group,y,fs.REPS)
    files={k+".csv":table(WORK/(k+".csv"),rows) for k,rows in results.items()}
    publish(SCORES,dict(files=files,plan=sha(LOCKED),parent=sha(COMPLETE),frozen=sha(FROZEN),
        synthetic=sha(SIM),seed=SEED,seeds=SEEDS,missing=0,n=SIZES["cal"],arms=len(ALL),pairs=len(PAIRS),
        joint_seconds=monotonic()-start,utc=utc(),label_loads=len(y),
        notes="Development only. Seven disjoint slices, shared once across both groups. Not independent.",
        original_paper_scoring=False,earlier_review=False))
    return verify()


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("action",choices=("lock","freeze","simulate","joint","verify"))
    a=parser.parse_args()
    with UNIQUE.open("a+") as handle,parent.GUARD.open("a+") as guard:
        for lock in (handle,guard):flock(lock,LOCK_EX|LOCK_NB)
        if a.action=="lock":print(plans())
        elif a.action=="freeze":print(len(freeze_all()))
        elif a.action=="simulate":challenge()
        elif a.action=="joint":print(assess()["n"])
        elif a.action=="verify":print(verify()["n"])
