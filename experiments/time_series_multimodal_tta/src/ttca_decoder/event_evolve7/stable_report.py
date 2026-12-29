"""Second training period only. Compare the learned query against equally many random training contrasts."""
from stable_reader import *
import choice_report as cr
import edition_report as er
from scores import correct_test

TREAT=PLANS+MODEL_NAMES
ROUTINE="routine"
BASELINE=RETAIN/"second_frozen.json"
SIGNED=RETAIN/"complete.json"
DIMS=("accepted","quoted","agrees","unmatched","malformed","stopped","fallback","publisher",
      "vs_auto","vs_refit","vs_matched","topic_change","query_change")
ORIGINAL=tuple(k+"_top"for k in MODEL_NAMES)


def terms():
    return dict(code=sha(Path(__file__)),readings=sha(ASKED),rows=[sha(response_(m))for m in JOBS],
          laws=sha(CONFIGURE),reference=sha(cr.CLOSED),prior_predictions=sha(cr.BOUND),
          panels=list(TREAT),seeds=list(SEEDS),eligible=registered()["use_labels"],primary=SUPPORT,
          blocks=list(er.LENGTHS),samples=er.DRAWS,
          metrics="Only assess training return on eligible series. Use exact comparisons on verified responses. Do not equate evidence verification, improved probability and correct classification.")


def bind_rows():
    cr.report(True)
    known=completed_stable()
    reference=top_rows(B)
    new={(r["id"],r["route"]):r for r in plan_stable()["records"]}
    assert len(new)==107*len(SEEDS)*len(PLANS)
    old={(v["id"],v["seed"],v["author"]):v for v in read(cr.BOUND)["rows"]if v["arm"]in ORIGINAL}
    assert len(old)==107*len(SEEDS)*len(MODEL_NAMES)
    allowed=registered()["use_labels"]
    rows=[]
    with expanded():
        for t,i in queries(B):
            z=data(t,B)
            uid=str(z["ids"][i])
            for j,b in enumerate(SEEDS):
                family={k:new[uid,new_tag(k,b)]for k in PLANS}
                family.update({k:reference[uid,cr.agent(k,b)]for k in MODEL_NAMES})
                for g in TREAT:
                    rec=family[g]
                    assert rec["i"]==i and rec["task"]==t and rec["id"]==uid and rec["stage"]==B
                    assert rec["cut"]==z["times"][i]and rec["end"]==z["end"][i]
                    if rec["uid"]:assert valid(detail(rec["uid"]),PLACES[t],rec["cut"],rec["end"])
                    if g in PLANS:
                        test=info(rec,known)
                        after=update(z["p"][j,i],rec,known).tolist()if t in allowed else []
                    else:
                        test=old[uid,b,g]
                        assert (rec["uid"],rec["checksum"])==(test["article"],test["passage"])
                        after=test["p"]
                    fallback=not rec["uid"]
                    exact=None;prior=[]
                    if t in allowed:
                        prior=z["p"][j,i].tolist()
                        exact=prior==after
                        if fallback:assert exact
                        np.testing.assert_allclose(sum(after),1.,atol=1.e-9)
                    else:assert after==[]
                    same={k:rec["checksum"]==family[k]["checksum"]for k in ("auto",ADD,SHUFFLE)}
                    for source in family.values():
                        if rec["query"]==source["query"]:assert rec["checksum"]==source["checksum"]
                    rows.append(dict(task=t,i=i,id=uid,seed=b,arm=g,
                       malformed=rec["status"]=="invalid",unmatched=rec["status"]=="search"and not rec["uid"],
                       stopped=rec["status"]=="stop",fallback=fallback,article=rec["uid"],passage=rec["checksum"],
                       publisher=rec["new_doc"],accepted=test["accepted"],quoted=test["quoted"],agrees=test["agrees"],
                       exact_prior=exact,prior=prior,p=after,vs_auto=not same["auto"],vs_refit=not same[ADD],
                       vs_matched=not same[SHUFFLE],topic_change=rec["topic"]!=family[ADD]["topic"],
                       query_change=rec["query"]!=family[ADD]["query"]))
    assert len(rows)==107*len(SEEDS)*len(TREAT)
    return rows


def bind_stability():
    if not BASELINE.exists():
        t0=monotonic()
        examples=bind_rows()
        publish(BASELINE,dict(spec=terms(),rows=examples,seconds=monotonic()-t0,utc=utc()))
    v=read(BASELINE)
    assert v["spec"]==terms()
    return v["rows"]


def reward(rows):
    old=SEARCH/"outcomes.csv"
    assert sha(old)==read(cr.CLOSED)["files"]["outcomes"]
    saved={}
    def key_(x):return x["id"],int(x["seed"]),x["article"],x["passage"]
    with old.open()as f:
        for r in csv.DictReader(f):
            if not r["value"]:continue
            k=key_(r)
            v=float(r["value"])
            assert k not in saved or saved[k]==v
            saved[k]=v
    allowed=registered()["use_labels"]
    labels={}
    output=[]
    for x in rows:
        k=key_(x)
        t=x["task"]
        value=None
        if t in allowed:
            if k not in saved:
                assert x["arm"]in PLANS
                if t not in labels:labels[t]=raw(t,B)
                saved[k]=float(one_reward(np.array(x["prior"]),np.array(x["p"]),labels[t][x["i"]]))
            value=saved[k]
            if x["exact_prior"]:assert value==0
        else:assert not x["prior"]and not x["p"] and x["exact_prior"]is None
        output.append({a:b for a,b in x.items()if a not in ("prior","p")}|dict(value=value))
    return output


def build_grid(rows,allowed):
    a={(r["task"],r["arm"],r["seed"],r["i"]):r for r in rows}
    assert len(a)==len(rows)
    z={}
    for t in TASKS:
        n=len(phases(t,B))
        fields=(*DIMS,"value","exact_prior")if t in allowed else DIMS
        for g in TREAT:
            d={k:np.array([[a[t,g,b,i][k]for b in SEEDS]for i in range(n)],float)for k in fields}
            assert all(np.isfinite(v).all()for v in d.values())
            assert (d["accepted"]==d["agrees"]*d["quoted"]).all()
            assert (d["fallback"]==d["malformed"]+d["stopped"]+d["unmatched"]).all()
            if t in allowed:assert np.all(d["fallback"]<=d["exact_prior"])
            z[t,g]=d
        if t in allowed:z[t,ROUTINE]={"value":np.zeros((n,len(SEEDS)))}
    return z


def diagnostic(z,allowed):
    items=[]
    for task in er.GROUPS:
        for method in TREAT:
            entry=dict(task=task,arm=method,n=sum(len(z[u,method]["accepted"])for u in er.subset(task)))
            for k in (*DIMS,"exact_prior","value"):
                if task not in allowed and k not in DIMS:
                    entry[k]=entry[k+"_sd"]=None
                    continue
                out=er.average({u:z[u,method][k]for u in er.subset(task)},task)
                entry[k]=float(out.mean())
                entry[k+"_sd"]=float(out.std(ddof=1))
            items.append(entry)
    return items


def paired(z,allowed,reps=er.DRAWS):
    dates={t:data(t,B)["dates"].tolist()for t in TASKS}
    result=[]
    pairs=[(SUPPORT,r)for r in TREAT[1:]]+[(SHUFFLE,ADD)]
    for block in er.LENGTHS:
        w=er.time_blocks(dates,er.CALENDAR,block,reps)
        for metric,targets in (("accepted",er.GROUPS),("value",allowed)):
            controls=pairs if metric=="accepted"else pairs+[(a,ROUTINE)for a in TREAT]
            for lhs,rhs in controls:
                delta={t:z[t,lhs][metric]-z[t,rhs][metric]for t in TASKS if metric=="accepted"or t in allowed}
                draws={k:w[k]@a.mean(1)for k,a in delta.items()}
                for t in targets:
                    members=er.subset(t)
                    n=sum(len(delta[k])for k in members)
                    if t=="pooled":sim=sum(draws.values())/n
                    else:sim=np.stack([draws[k]/len(delta[k])for k in members]).mean(0)
                    means=er.average(delta,t)
                    np.testing.assert_allclose(means.mean(),sim[0],atol=1e-12)
                    lo,hi=np.quantile(sim[1:],[.025,.975])
                    row=dict(task=t,metric=metric,arm=lhs,control=rhs,block=block,n=n,gain=float(sim[0]),
                         sd=float(means.std(ddof=1)),low=float(lo),high=float(hi))
                    for j,b in enumerate((*SEEDS,"majority")):
                        plus=minus=prob=None
                        if metric=="accepted":
                            l,r=(np.concatenate([z[k,a][metric]for k in members])for a in (lhs,rhs))
                            def label(x):return x.sum(1)>=2 if b=="majority"else x[:,j].astype(bool)
                            test=correct_test(label(l),label(r))
                            plus,minus,prob=(test[k]for k in ("fixes","harms","mcnemar_p"))
                        row.update({f"gain_{b}":plus,f"loss_{b}":minus,f"p_{b}":prob})
                    result.append(row)
    return result


def reproduce(items):
    file=SEARCH/"metrics.csv"
    assert sha(file)==read(cr.CLOSED)["files"]["metrics"]
    with file.open()as f:old={(r["task"],r["arm"]):r for r in csv.DictReader(f)}
    count=0
    for entry in items:
        if entry["arm"]in PLANS:continue
        ref=old[entry["task"],entry["arm"]+"_top"]
        for k in ("accepted","quoted","fallback","malformed","stopped","exact_prior","value"):
            if ref[k]:np.testing.assert_allclose(float(ref[k]),entry[k],rtol=0,atol=1e-12)
            else:assert entry[k]is None
        count+=1
    assert count==len(MODEL_NAMES)*len(er.GROUPS)
    return count


def dry_():
    rng=np.random.default_rng(SEED)
    z={}
    allowed=TASKS[:1]
    for t in TASKS:
        shape=(len(phases(t,B)),len(SEEDS))
        for g in TREAT:
            d={k:np.zeros(shape)for k in DIMS}
            d["accepted"]=(rng.random(shape)>.5).astype(float)
            if t in allowed:d.update(exact_prior=np.zeros(shape),value=rng.normal(size=shape))
            z[t,g]=d
        if t in allowed:z[t,ROUTINE]={"value":np.zeros(shape)}
    m=diagnostic(z,allowed)
    d=paired(z,allowed,32)
    assert all(r["metric"]=="accepted"or r["task"]in allowed for r in d)
    assert all(not r["arm"]==r["control"]for r in d)
    return len(m),len(d)


def result(verify=False):
    assert BASELINE.exists()and read(BASELINE)["spec"]==terms()
    if verify:assert SIGNED.exists()
    if not SIGNED.exists():
        start=monotonic()
        allowed=registered()["use_labels"]
        rows=reward(bind_stability())
        z=build_grid(rows,allowed)
        items=diagnostic(z,allowed)
        controls=reproduce(items)
        files=dict(metrics=items,paired=paired(z,allowed),assignments=rows)
        sources={k:table(RETAIN/(k+".csv"),v)for k,v in files.items()}
        publish(SIGNED,dict(source=sha(BASELINE),files=sources,matched=controls,utc=utc(),seconds=monotonic()-start,
                caveat="Second training block, no new holdout. The matched subset uses one fixed draw across three "
                   "training seeds. Time blocks quantify sampling within tasks, not new training draws. Only "
                   "the preflight-qualified series provides signed prediction utility. Exact tests use the "
                   "verified-answer indicator; no class comparison or extensive search for the best model."))
    rc=read(SIGNED)
    assert rc["source"]==sha(BASELINE)
    for k,h in rc["files"].items():assert sha(RETAIN/(k+".csv"))==h
    return rc["utc"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("dry","freeze","report","verify"))
    args=cli.parse_args()
    with exclusive("feedback"):
        if args.mode=="dry":print(dry_())
        elif args.mode=="freeze":print(len(bind_stability()))
        else:print(result(args.mode=="verify"))
