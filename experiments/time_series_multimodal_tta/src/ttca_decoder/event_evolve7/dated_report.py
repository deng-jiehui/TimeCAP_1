"""Globally dated training diagnostics. No selection by label outcomes or verification rates."""
from dated_reader import *
import stable_report as prior
import edition_report as er
import position_report as shift
from scores import correct_test

FROZEN_ON=CALRUN/"fixed.json"
COMPLETE_ON=CALRUN/"report.json"
METHODS=(AFFIRM,CHECK,RAW,"auto",BASIC)
DIMENSIONS=("accepted","agrees","quoted","fallback","malformed","stopped","unmatched","publisher",
            "not_auto","not_all","other_question","other_topic")


def protocol_():
    return dict(calendar=sha(CALENDAR),eligibility=sha(PRE),rule=sha(CHRON),program=sha(Path(__file__)),
        fitting=sha(WEIGHTSET),writing=sha(MADE),rows=sha(READSET),original=sha(prior.BASELINE),permuted=sha(shift.CLOSE),
        original_log=sha(prior.SIGNED),readers=[sha(replies_(j))for j in JOBS],arms=list(METHODS),
        blocks=list(er.LENGTHS),seeds=list(SEEDS),draws=er.DRAWS,return_diagnostic=registered()["use_labels"],
        description="All training positions and all assigned seeds, including failures. Train on timely document "
          "contrasts only, without target feedback. Previously qualified outcomes are scored retrospectively "
          "to interpret behavior, not to update, select, or claim efficacy. Other tasks have no outcome access.")


def forecasts():
    prior.result(True)
    training=material_()
    inputs=checked_reader()
    diagnostic_tasks=registered()["use_labels"]
    old={(v["id"],v["arm"],v["seed"]):v for v in read(prior.BASELINE)["rows"]if v["arm"]in ("auto",BASIC)}
    present={(v["id"],v["route"]):v for v in selected()["records"]}
    earlier=top_rows(B)
    assert len(present)==107*len(SEEDS)*len(ALGOS)
    assert len(old)==107*len(SEEDS)*2
    cases=[]
    with expanded():
        for t,i in queries(B):
            z=data(t,B)
            uid=str(z["ids"][i])
            slot=training["slots"][uid]
            assert slot["last"]<slot["cut"]==z["times"][i]
            for j,b in enumerate(SEEDS):
                docs={g:present[uid,new_tag(g,b)]for g in ALGOS}
                docs.update({g:earlier[uid,g]for g in ("auto",BASIC)})
                for g in METHODS:
                    a=docs[g]
                    assert a["task"]==t and a["i"]==i and a["stage"]==B
                    assert a["cut"]==slot["cut"]and a["end"]==z["end"][i]
                    if a["uid"]:assert valid(detail(a["uid"]),PLACES[t],a["cut"],a["end"])
                    if g in ALGOS:
                        assert a["prefix"]==slot["history"]
                        details=info(a,inputs)
                        pred=update(z["p"][j,i],a,inputs).tolist()if t in diagnostic_tasks else []
                    else:
                        details=old[uid,g,b]
                        assert (a["uid"],a["checksum"])==(details["article"],details["passage"])
                        pred=details["p"]
                    fallback=not a["uid"]
                    exact=None;start=[]
                    if t in diagnostic_tasks:
                        start=z["p"][j,i].tolist()
                        exact=pred==start
                        if fallback:assert exact
                        assert np.isclose(sum(pred),1.)
                    else:assert pred==[]
                    def differs(other):return lag.different_input(a,docs[other])
                    cases.append(dict(task=t,id=uid,i=i,arm=g,seed=b,article=a["uid"],passage=a["checksum"],
                         cut=slot["cut"],training_end=slot["last"]if g in ALGOS else None,prefix=a.get("prefix",""),
                         accepted=details["accepted"],quoted=details["quoted"],agrees=details["agrees"],
                         fallback=fallback,malformed=a["status"]=="invalid",stopped=a["status"]=="stop",
                         unmatched=a["status"]=="search"and not a["uid"],publisher=a["new_doc"],
                         not_auto=differs("auto"),not_all=differs(RAW),other_question=a["query"]!=docs[RAW]["query"],
                         other_topic=a["topic"]!=docs[RAW]["topic"],exact_prior=exact,prior=start,p=pred))
    assert len(cases)==107*len(METHODS)*len(SEEDS)
    return cases


def fixed_():
    if not FROZEN_ON.exists():
        start=monotonic()
        content=forecasts()
        publish(FROZEN_ON,dict(spec=protocol_(),records=content,seconds=monotonic()-start,utc=utc()))
    v=read(FROZEN_ON)
    assert v["spec"]==protocol_()
    return v["records"]


def retrospective():
    import fresh_report as repeated
    repeated.evaluate(True)
    # Reuse returns by (origin, seed, document, passage) across all previous matched rows.
    cache={}
    def identity(q):return q["id"],int(q["seed"]),q["article"],q["passage"]
    for path,receipt in ((lag.DRIFT/"outcomes.csv",repeated.CHECKED),
                       (shift.RESP/"outcomes.csv",shift.CLOSE),
                       (RETAIN/"assignments.csv",prior.SIGNED),(SEARCH/"outcomes.csv",prior.cr.CLOSED)):
        assert sha(path)==read(receipt)["files"][path.stem]
        with path.open()as f:
            for x in csv.DictReader(f):
                if not x["value"]:continue
                loc=identity(x)
                v=float(x["value"])
                assert loc not in cache or cache[loc]==v
                cache[loc]=v
    allowed=registered()["use_labels"]
    answers={};rows=[]
    for r in fixed_():
        t=r["task"]
        k=identity(r)
        v=None
        if t in allowed:
            if k not in cache:
                assert r["arm"]in ALGOS
                if t not in answers:answers[t]=raw(t,B)
                cache[k]=float(one_reward(np.array(r["prior"]),np.array(r["p"]),answers[t][r["i"]]))
            v=cache[k]
            if r["exact_prior"]:assert v==0.
        else:assert not r["p"]and not r["prior"]and r["exact_prior"]is None
        rows.append({k:v for k,v in r.items()if k not in ("p","prior")}|dict(value=v))
    return rows


def summarize(rows,allowed,reps=er.DRAWS):
    with patch.multiple(prior,TREAT=METHODS,DIMS=DIMENSIONS,SUPPORT=AFFIRM,SHUFFLE=CHECK,ADD=RAW):
        z=prior.build_grid(rows,allowed)
        summary=prior.diagnostic(z,allowed)
        pairs=prior.paired(z,allowed,reps)
        # Compare other dated authors to each untrained control separately, with the same block weights.
        for first in (RAW,CHECK):
            names=(first,)+tuple(k for k in METHODS if k!=first)
            with patch.multiple(prior,TREAT=names,SUPPORT=first):
                pairs.extend(r for r in prior.paired(z,allowed,reps)
                      if r["arm"]==first and r["control"]in ("auto",BASIC))
    assert not any(q["arm"]==q["control"] for q in pairs)
    assert len(set((r["task"],r["metric"],r["arm"],r["control"],r["block"])for r in pairs))==len(pairs)
    return summary,pairs


def calibration_check(means):
    file=RETAIN/"metrics.csv"
    assert sha(file)==read(prior.SIGNED)["files"]["metrics"]
    with file.open()as f:old={(r["task"],r["arm"]):r for r in csv.DictReader(f)}
    n=0
    for r in means:
        if r["arm"]in ALGOS:continue
        ref=old[r["task"],r["arm"]]
        for k in ("accepted","quoted","malformed","exact_prior","value"):
            if not ref[k]:assert r[k]is None
            else:np.testing.assert_allclose(r[k],float(ref[k]),atol=1.e-12,rtol=0.)
        n+=1
    assert n==2*len(er.GROUPS)
    return n


def simulate_():
    rng=np.random.default_rng(SEED)
    rows=[]
    for t,i in queries(B):
        for g in METHODS:
            for seed in SEEDS:
                val=int(rng.integers(2))
                r={k:False for k in DIMENSIONS}
                r.update(task=t,i=i,arm=g,seed=seed,accepted=val,quoted=val,agrees=val,exact_prior=False,value=val*.01)
                rows.append(r)
    m,p=summarize(rows,TASKS[:1],32)
    assert len(m)==len(er.GROUPS)*len(METHODS)
    assert all(x["value"]is None for x in m if x["task"]!=TASKS[0])
    return len(m),len(p)


def report_dated(verify=False):
    assert FROZEN_ON.exists()and read(FROZEN_ON)["spec"]==protocol_()
    if verify:assert COMPLETE_ON.exists()
    if not COMPLETE_ON.exists():
        t0=monotonic()
        rows=retrospective()
        means,pairs=summarize(rows,registered()["use_labels"])
        n=calibration_check(means)
        tables=dict(metrics=means,paired=pairs,outcomes=rows)
        files={k:table(CALRUN/(k+".csv"),v)for k,v in tables.items()}
        import fresh_report as repeated
        publish(COMPLETE_ON,dict(frozen=sha(FROZEN_ON),files=files,matched=n,cache=sha(repeated.CHECKED),
                  seconds=monotonic()-t0,utc=utc(),limits="Training-only verification comparisons. No qualified "
                    "forecast reward on the joint earlier screens. No conclusion from outcome monitoring."))
    note=read(COMPLETE_ON)
    import fresh_report as repeated
    assert note["frozen"]==sha(FROZEN_ON)and note["cache"]==sha(repeated.CHECKED)
    for k,h in note["files"].items():assert sha(CALRUN/(k+".csv"))==h
    return note["utc"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("dry","freeze","report","verify"))
    a=cli.parse_args()
    with session_("final"):
        if a.mode=="dry":print(simulate_())
        elif a.mode=="freeze":print(len(fixed_()))
        else:print(report_dated(a.mode=="verify"))
