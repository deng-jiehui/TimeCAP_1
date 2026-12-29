"""Evaluate choices committed before second-period common verification. No label reads or new forecasts."""
from initiative_policy import *
import syntax_fallback as resilience
from scores import correct_test
import edition_report as er

HYPOTHESIS=MEM/"evaluation.json"
SIGNOFF=MEM/"results.json"
DEFAULT_="automatic"
ALWAYS="always"
BASE="auto"
TRAITS=("accepted","agent_request","withheld","invalid","stopped","fallback","agent_only","automatic_only",
        "both_verified","same_reading","different_source")
CELLS_=((BASE,DEFAULT_),)+tuple((g,m) for g in USERS for m in (ALWAYS,*ACTION_MODES))


def contrasts_():
    for g in USERS:
        for ref in ((BASE,DEFAULT_),(g,ALWAYS),(g,REVERSE)):
            yield (g,POSITIVE),ref
    yield (COMMON,POSITIVE),(RAW,POSITIVE)
    yield (COMMON,POSITIVE),(SHAM,POSITIVE)
    yield (COMMON,POSITIVE),(BASIC,POSITIVE)


def evaluation_plan(make=False):
    register_()
    des=resilience.design()
    spec=dict(evaluation=sha(Path(__file__)),mechanism=sha(LEARNER),plan=sha(resilience.PLAN_F),
      sources=list(USERS),methods=[list(a)for a in CELLS_],retrospective=des["monitored"],seeds=list(SEEDS),
      pairs=[[list(a),list(b)]for a,b in contrasts_()],blocks=list(er.LENGTHS),draws=er.DRAWS,
      interpretation="Training diagnostic only. Identical common verification and reading budget. Automatic "
         "query only vs every valid agent query, prior-positive selection and within-task permuted evidence. "
         "All latter methods keep explicit stops and use automatic on syntax error. Relative to the same "
         "automatic origin separately count newly supported and no-longer supported cases. No forecast labels. "
         "Previously recorded training returns only. Exact tests on majority verification only. Unadjusted "
         "time blocks, one fixed permutation for the negative control. Do not use to choose a method.")
    if not HYPOTHESIS.exists():
        assert make and not COHORT.exists()and not DECISIONS.exists()
        publish(HYPOTHESIS,dict(spec=spec,utc=utc()))
    assert read(HYPOTHESIS)["spec"]==spec
    return spec


def make_(actor,auto_,arm,mode,choice):
    assert choice in ("author","auto","stop")
    assert (choice=="stop")==actor["stopped"]
    if actor["malformed"]:assert choice=="auto"
    selected=auto_ if choice=="auto"else actor
    if choice=="author":assert not actor["malformed"]and not actor["stopped"]
    verified=selected["accepted"]
    assert float(verified)-float(auto_["accepted"])==int(selected["agent_only"])-int(selected["automatic_only"])
    return dict(task=actor["task"],id=actor["id"],i=actor["i"],seed=actor["seed"],arm=arm,mode=mode,
         action=choice,agent_request=choice=="author",withheld=choice=="auto"and arm!=BASE and not actor["malformed"],
         invalid=actor["malformed"],stopped=actor["stopped"],fallback=selected["fallback"],
         source=selected["source"],article=selected["article"],passage=selected["passage"],
         accepted=verified,agent_only=selected["agent_only"],automatic_only=selected["automatic_only"],
         both_verified=selected["both_verified"],same_reading=selected["same_reading"],
         different_source=selected["different_source"],value=selected["value"],gated=selected["gated"])


def observed():
    # Require the two result ledgers to match the preregistered assignment and input requests.
    decisions=assignments_(True)
    assert read(DECISIONS)["utc"]<=read(ASSIGNMENT)["utc"]
    assigned={(x["id"],x["seed"],x["arm"],x["policy"]):x for x in decisions}
    assert len(decisions)==len(assigned)==107*len(SEEDS)*len(USERS)*2
    inputs={(x["id"],x["route"]):x for x in read(ASSIGNMENT)["records"]}
    resilience.analyze(True)
    records={}
    with (resilience.AREA/"outcomes.csv").open()as f:
        for v in csv.DictReader(f):
            g=v["arm"]
            if v["mode"]!=("assigned"if g==BASE else "retry"):continue
            for k in ("accepted","agent_only","automatic_only","both_verified","same_reading","different_source",
                      "malformed","stopped","fallback"):
                assert v[k]in ("True","False")
                v[k]=v[k]=="True"
            for k in ("seed","i"):v[k]=int(v[k])
            for k in ("value","gated"):v[k]=float(v[k])if v[k]else None
            records[v["id"],v["seed"],g]=v
    assert len(records)==107*len(SEEDS)*len(AUTHORS)
    out=[]
    for (uid,b,g),x in records.items():
        a=records[uid,b,BASE]
        if g==BASE:
            out.append(make_(a,a,BASE,DEFAULT_,"auto"))
            continue
        action="auto"if x["malformed"]else "stop"if x["stopped"]else "author"
        out.append(make_(x,a,g,ALWAYS,action))
        source=inputs[uid,BASIC if g==BASIC else new_tag(g,b)]
        for mode in ACTION_MODES:
            row=assigned[uid,b,g,mode]
            assert row["i"]==x["i"]and row["latest"]<row["cut"]==source["cut"]
            assert row["automatic"]==digest(inputs[uid,BASE]["query"])and row["request"]==digest(source["query"])
            assert (row["credit"]>0)==(row["action"]=="author")
            out.append(make_(x,a,g,mode,row["action"]))
    return out


def numbers(rows,eligible):
    unique={(x["task"],x["i"],x["arm"],x["mode"],x["seed"]):x for x in rows}
    assert len(unique)==len(rows)
    values={}
    for t in TASKS:
        keys=(*TRAITS,"value","gated")if t in eligible else TRAITS
        for g,m in CELLS_:
            u={k:np.asarray([[unique[t,i,g,m,b][k]for b in SEEDS]for i in range(len(phases(t,B)))],float)
                        for k in keys}
            assert all(np.isfinite(v).all()for v in u.values())
            assert (u["accepted"]==u["agent_only"]+u["both_verified"]).all()
            assert (u["accepted"]-u["agent_only"]+u["automatic_only"]==
                         values.get((t,(BASE,DEFAULT_)),u)["accepted"]).all()
            values[t,(g,m)]=u
    return values

def summarize(data_,allowed,rep=er.DRAWS):
    with patch.multiple(resilience,units=lambda:CELLS_,comparisons=contrasts_,tabulate=numbers,OBS=TRAITS):
        means,tests=resilience.summarize_(data_,allowed,rep)
    assert len(means)==len(er.GROUPS)*len(CELLS_)
    assert len(tests)==len(list(contrasts_()))*(len(er.GROUPS)+2*len(allowed))*len(er.LENGTHS)
    return means,tests


def confirm_baseline(means):
    # Reconstruct the two anchors from the previous whole-population report.
    path=resilience.AREA/"metrics.csv"
    assert sha(path)==read(resilience.DONE_F)["files"]["metrics"]
    with path.open()as f:anchors={(x["task"],x["arm"],x["mode"]):x for x in csv.DictReader(f)}
    count=0
    for row in means:
        if row["mode"]in ACTION_MODES:continue
        ref=anchors[row["task"],row["arm"],"assigned"if row["arm"]==BASE else "retry"]
        for key in ("accepted","agent_only","automatic_only","same_reading","different_source","value","gated"):
            if row[key]is None:assert not ref[key]
            else:np.testing.assert_allclose(row[key],float(ref[key]),rtol=0,atol=1e-12)
        count+=1
    assert count==len(AUTHORS)*len(er.GROUPS)
    return count


def report_(verify=False):
    config=evaluation_plan()
    spec=dict(contract=sha(HYPOTHESIS),weights=sha(COHORT),actions=sha(DECISIONS),primary=sha(ASSIGNMENT),
           support=sha(resilience.DONE_F))
    if verify:assert SIGNOFF.exists()
    if not SIGNOFF.exists():
        start=monotonic()
        rows=observed()
        metrics,diff=summarize(rows,config["retrospective"])
        count=confirm_baseline(metrics)
        files={k:table(MEM/(k+".csv"),entries)for k,entries in
               dict(metrics=metrics,paired=diff,outcomes=rows).items()}
        publish(SIGNOFF,dict(spec=spec,files=files,seconds=monotonic()-start,utc=utc(),
                           verified=count,forecast_labels=False))
    v=read(SIGNOFF)
    assert v["spec"]==spec
    for k,h in v["files"].items():assert sha(MEM/(k+".csv"))==h
    return v["utc"]


def test_():
    sims=[]
    for t in TASKS:
        for i in range(len(phases(t,B))):
            for b in SEEDS:
                a=dict(id=str(i),task=t,i=i,seed=b,accepted=False,agent_only=False,automatic_only=False,
                    both_verified=False,same_reading=True,different_source=False,fallback=False,stopped=False,
                    malformed=False,source="a",article="a",passage="1",value=0.,gated=0.)
                other=dict(a,source="b",article="b",accepted=True,agent_only=True,same_reading=False,
                           different_source=True,value=.001,gated=.001)
                for g,m in CELLS_:
                    if g==BASE:sims.append(make_(a,a,BASE,m,"auto"))
                    else:sims.append(make_(other,a,g,m,"author"if m!=REVERSE else "auto"))
    means,diffs=summarize(sims,TASKS[:1],32)
    for r in diffs:
        if r["metric"]!="accepted":continue
        assert r["gain"]==(1. if r["control"]in (DEFAULT_,REVERSE)else 0.)
    return len(means),len(diffs)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("step",choices=("test","register","report","verify"))
    k=p.parse_args().step
    with locked_task("experience_compare"):
        if k=="test":print(test_())
        elif k=="register":print(evaluation_plan(True)["retrospective"])
        else:print(report_(k=="verify"))
