"""Measure changes attributable to fresh search words. Resolve only eligible training outcomes."""
from fresh_queries import *
import stable_report as srp
from scores import correct_test
import edition_report as er

DECIDED=DRIFT/"assignments.json"
CHECKED=DRIFT/"result.json"
FIELDS=("accepted","quoted","agrees","fallback","stopped","malformed","unmatched","same_time","publisher",
        "other_query","other_article","other_passage")
CASES=[(k,v)for k in SLATE for v in TIMINGS]


def contract():
    return dict(configuration=sha(REGISTRY),program=sha(Path(__file__)),data=sha(ACCESS_LOG),
        baseline=sha(srp.SIGNED),questions=sha(srp.BASELINE),bindings=[sha(output_(k))for k in JOBS],
        stage=B,arms=[g+"_"+v for g,v in CASES],eligible=registered()["use_labels"],seeds=list(SEEDS),
        draws=er.DRAWS,blocks=list(er.LENGTHS),report="All 107 training positions. No filtering on success or change. "
          "Earliest valid requests are identical by initialization. Missing first requests are not imputed.")


def decide_samples():
    srp.result(True)
    bank=final_bank()
    prior=read(srp.BASELINE)
    past={(a["id"],a["arm"],a["seed"]):a for a in prior["rows"]}
    assert len(past)==107*len(SEEDS)*len(SLATE)
    raw_=delayed_plan()["records"]
    matches={(a["id"],a["route"],a["condition"]):a for a in raw_}
    assert len(matches)==len(raw_)
    allowed=registered()["use_labels"]
    out=[]
    with expanded():
        for t,i in queries(B):
            z=data(t,B)
            uid=str(z["ids"][i])
            for g,v in CASES:
                for j,b in enumerate(SEEDS):
                    tag=g if g in ("auto",BASIC)else new_tag(g,b)
                    record=matches[uid,tag,v]
                    ref=past[uid,g,b]
                    assert record["task"]==t and record["i"]==i and record["cut"]==z["times"][i]
                    assert record["origin"]<=record["cut"]and record["end"]==z["end"][i]
                    assert bool(record["uid"])!=ref["fallback"]
                    if record["uid"]:assert valid(detail(record["uid"]),PLACES[t],record["cut"],record["end"])
                    if v==CURRENT:assert not record["other_query"]and not record["other_passage"]
                    if not record["other_passage"]:
                        assert ref["passage"]==record["checksum"]
                        assessment=ref
                        post=ref["p"]
                    else:
                        assessment=info(record,bank)
                        post=update(z["p"][j,i],record,bank).tolist()if t in allowed else []
                    exact=None
                    if t in allowed:
                        assert z["p"][j,i].tolist()==ref["prior"]
                        assert len(post)==len(ref["prior"])and np.isclose(np.sum(post),1.)
                        exact=post==ref["prior"]
                        if ref["fallback"]:assert exact
                    else:assert post==[]
                    out.append(dict(task=t,i=i,id=uid,arm=g+"_"+v,writer=g,timing=v,seed=b,article=record["uid"],
                        passage=record["checksum"],previous=record["from_id"],same_time=i==record["asked"],
                        accepted=assessment["accepted"],quoted=assessment["quoted"],agrees=assessment["agrees"],
                        malformed=ref["malformed"],stopped=ref["stopped"],unmatched=ref["unmatched"],fallback=ref["fallback"],
                        publisher=record["new_doc"],other_query=record["other_query"],other_article=record["other_article"],
                        other_passage=record["other_passage"],exact_prior=exact,p=post))
    assert len(out)==107*len(CASES)*len(SEEDS)
    return out


def lock_choices():
    if not DECIDED.exists():
        start=monotonic()
        rows=decide_samples()
        publish(DECIDED,dict(spec=contract(),rows=rows,utc=utc(),seconds=monotonic()-start))
    q=read(DECIDED)
    assert q["spec"]==contract()
    return q["rows"]


def join(rows):
    def key(x):return x["id"],int(x["seed"]),x["article"],x["passage"]
    seen={}
    for path,record in ((RETAIN/"assignments.csv",srp.SIGNED),(SEARCH/"outcomes.csv",srp.cr.CLOSED)):
        assert sha(path)==read(record)["files"][path.stem]
        with path.open()as f:
            for x in csv.DictReader(f):
                if not x["value"]:continue
                slot=key(x)
                gain=float(x["value"])
                assert slot not in seen or seen[slot]==gain
                seen[slot]=gain
    truth={};out=[]
    valid_tasks=registered()["use_labels"]
    for r in rows:
        k=key(r);t=r["task"]
        utility=None
        if t in valid_tasks:
            if k not in seen:
                assert r["timing"]!=CURRENT and r["other_passage"]
                if t not in truth:truth[t]=raw(t,B)
                p=data(t,B)["p"][SEEDS.index(r["seed"]),r["i"]]
                seen[k]=float(one_reward(p,np.array(r["p"]),truth[t][r["i"]]))
            utility=seen[k]
            if r["exact_prior"]:assert utility==0
        else:assert r["p"]==[]
        out.append({k:v for k,v in r.items()if k!="p"}|dict(value=utility))
    return out


def grid(rows,eligible):
    table_={(a["task"],a["i"],a["arm"],a["seed"]):a for a in rows}
    assert len(rows)==len(table_)
    z={}
    for t in TASKS:
        fields=(*FIELDS,"value","exact_prior")if t in eligible else FIELDS
        for g,v in CASES:
            arm=g+"_"+v
            tab={k:np.array([[table_[t,i,arm,b][k]for b in SEEDS]for i in range(len(phases(t,B)))],float)
                for k in fields}
            assert all(np.isfinite(x).all()for x in tab.values())
            assert (tab["accepted"]==tab["quoted"]*tab["agrees"]).all()
            assert (tab["fallback"]==tab["malformed"]+tab["stopped"]+tab["unmatched"]).all()
            assert (tab["other_passage"]<=tab["other_query"]).all()
            if v!=CURRENT:
                original=z[t,g+"_"+CURRENT]
                assert np.array_equal(tab["fallback"],original["fallback"])
                same=tab["other_passage"]==0
                for key in (("accepted","value")if t in eligible else ("accepted",)):
                    assert np.array_equal(tab[key][same],original[key][same])
            z[t,arm]=tab
    return z


def aggregate(z,eligible):
    with patch.multiple(srp,TREAT=tuple(g+"_"+v for g,v in CASES),DIMS=FIELDS):
        return srp.diagnostic(z,eligible)


def compare(z,eligible,reps=er.DRAWS):
    dates={t:data(t,B)["dates"].tolist()for t in TASKS}
    pairs=[(g+"_"+CURRENT,g+"_"+v)for g,v in CASES if v!=CURRENT]
    pairs.append((ADD+"_"+CURRENT,"auto_"+CURRENT))
    output=[]
    for length in er.LENGTHS:
        weights=er.time_blocks(dates,er.CALENDAR,length,reps)
        for lhs,rhs in pairs:
            for metric,groups in (("accepted",er.GROUPS),("value",eligible)):
                diff={t:z[t,lhs][metric]-z[t,rhs][metric]for t in TASKS if metric=="accepted"or t in eligible}
                samples={k:weights[k]@val.mean(1)for k,val in diff.items()}
                for t in groups:
                    tasks=er.subset(t)
                    n=sum(len(diff[u])for u in tasks)
                    if t=="pooled":sim=sum(samples.values())/n
                    else:sim=np.stack([samples[u]/len(diff[u])for u in tasks]).mean(0)
                    total=er.average(diff,t)
                    np.testing.assert_allclose(sim[0],total.mean(),atol=1e-12)
                    low,high=np.quantile(sim[1:],[.025,.975])
                    row=dict(task=t,metric=metric,arm=lhs,control=rhs,n=n,block=length,
                            gain=float(sim[0]),low=float(low),high=float(high),sd=float(total.std(ddof=1)))
                    for j,b in enumerate((*SEEDS,"majority")):
                        fixes=harms=p=None
                        if metric=="accepted":
                            def success(arm):
                                x=np.concatenate([z[q,arm][metric]for q in tasks])
                                return x.sum(1)>=2 if b=="majority"else x[:,j].astype(bool)
                            model=correct_test(success(lhs),success(rhs))
                            fixes,harms,p=model["fixes"],model["harms"],model["mcnemar_p"]
                        row.update({f"gain_{b}":fixes,f"loss_{b}":harms,f"p_{b}":p})
                    output.append(row)
    return output


def reproduce(means):
    src=RETAIN/"metrics.csv"
    assert sha(src)==read(srp.SIGNED)["files"]["metrics"]
    with src.open()as f:old={(r["task"],r["arm"]):r for r in csv.DictReader(f)}
    count=0
    for r in means:
        if not r["arm"].endswith("_"+CURRENT):continue
        source=old[r["task"],r["arm"].rsplit("_",1)[0]]
        for k in ("accepted","agrees","quoted","value","exact_prior","fallback","malformed"):
            if r[k]is None:assert source[k]==""
            else:np.testing.assert_allclose(float(source[k]),r[k],rtol=0,atol=1e-12)
        count+=1
    assert count==len(SLATE)*len(er.GROUPS)
    return count


def dry_test():
    allowed=TASKS[:1];z={}
    rng=np.random.default_rng(SEED)
    for t in TASKS:
        n=len(phases(t,B))
        for g,v in CASES:
            d={k:np.zeros((n,len(SEEDS)))for k in FIELDS}
            d["accepted"]=(rng.random((n,len(SEEDS)))>.5).astype(float)
            if t in allowed:d.update(value=d["accepted"]*.01,exact_prior=d["fallback"])
            z[t,g+"_"+v]=d
    result=aggregate(z,allowed)
    pairs=compare(z,allowed,32)
    assert all(r["metric"]=="accepted"or r["task"]in allowed for r in pairs)
    return len(result),len(pairs)


def evaluate(verify=False):
    assert DECIDED.exists()and read(DECIDED)["spec"]==contract()
    if verify:assert CHECKED.exists()
    if not CHECKED.exists():
        start=monotonic()
        rows=join(lock_choices())
        allowed=registered()["use_labels"]
        data_=grid(rows,allowed)
        means=aggregate(data_,allowed)
        count=reproduce(means)
        tables=dict(outcomes=rows,metrics=means,paired=compare(data_,allowed))
        hashed={k:table(DRIFT/(k+".csv"),v)for k,v in tables.items()}
        publish(CHECKED,dict(spec=sha(DECIDED),files=hashed,reproduced=count,utc=utc(),seconds=monotonic()-start,
                 caution="Original training only. A prior search can mention old facts, not old answers. "
                  "The verification target is the current model question, so interpret utility separately. "
                  "Unadjusted intervals, no selection. Exact tests measure supported answers only."))
    v=read(CHECKED)
    assert v["spec"]==sha(DECIDED)
    for k,h in v["files"].items():assert sha(DRIFT/(k+".csv"))==h
    return v["utc"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("dry","freeze","report","verify"))
    arg=cli.parse_args()
    with protect("evaluation"):
        if arg.mode=="dry":print(dry_test())
        elif arg.mode=="freeze":print(len(lock_choices()))
        else:print(evaluate(arg.mode=="verify"))
