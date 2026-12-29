"""Did learning what to open help? Bind choices and prediction changes before joining training feedback."""
from choice_train import *
import edition_report as er
import csv

BOUND=SEARCH/"second_frozen.json"
CLOSED=SEARCH/"summary.json"
POLICIES=(EXPERIENCE,COLD_CHOICE,TRAINED_CHOICE)
PANELS=tuple((model,v)for model in MODEL_NAMES for v in POLICIES)
MAIN=ADD+"_"+TRAINED_CHOICE
FIELDS=("accepted","agrees","quoted","fallback","stopped","malformed","unmatched","publisher","different",
        "different_question","new_verified","switch","skip","retained","exact_prior","edited_issue")


def conditions():
    return dict(code=sha(Path(__file__)),analysis=sha(HERE/"edition_report.py"),reference=sha(er.SUMMARY),
            header=sha(QUERIES),plan=sha(LAW),weights=sha(READY),credit=sha(PAIR_LOG),
            choices={mode:[sha(path_(mode)),*[sha(cache_path(mode,k))for k in JOBS]]for mode in MODES_},
            arms=[m+"_"+v for m,v in PANELS],primary=MAIN,seeds=list(SEEDS),blocks=list(er.LENGTHS),draws=er.DRAWS,
            purpose="Original training only. Outcome feedback restricted by the preflight. No decisions from these scores.")


def get_candidate(a):
    return a["id"],a["route"],a["chooser_seed"]


def agent(name,b):
    return name if name in ("auto",BASIC)else new_tag(name,b)


def assemble():
    options=registered()["use_labels"]
    known=complete(DYNAMIC)
    orig=top_rows(B)
    docs={get_candidate(z):z for s in (B,DYNAMIC)for z in prepare_(s)["rows"]}
    pending=[]
    with expanded():
        for t,i in queries(B):
            data_=data(t,B)
            uid=str(data_["ids"][i])
            for kind,v in PANELS:
                for j,b in enumerate(SEEDS):
                    tag=agent(kind,b)
                    first=orig[uid,tag]
                    comparator=orig[uid,agent(ADD,b)]
                    if v==EXPERIENCE:row=first
                    else:row=docs[uid,tag,b if v==TRAINED_CHOICE else None]
                    assert row["query"]==first["query"]and row["task"]==t and row["i"]==i
                    assert row["stage"]==B and row["cut"]==int(data_["times"][i])
                    if row["uid"]:assert valid(detail(row["uid"]),PLACES[t],row["cut"],row["end"])
                    result=info(row,known)
                    decision=row.get("choice",EXPERIENCE if row["uid"]else NA)
                    assert decision in (NA,EXPERIENCE,SKIP,"switch")
                    fallback=not row["uid"]
                    prior_same=False
                    posterior=[]
                    if t in options:
                        p=data_["p"][j,i]
                        updated_p=update(p,row,known)
                        prior_same=bool(np.array_equal(updated_p,p))
                        if fallback:assert prior_same
                        posterior=updated_p.tolist()
                    pending.append(dict(task=t,i=i,id=uid,seed=b,arm=kind+"_"+v,author=kind,method=v,
                        source=row["source"],article=row["uid"],passage=row["checksum"],
                        accepted=result["accepted"],quoted=result["quoted"],agrees=result["agrees"],
                        fallback=fallback,stopped=first["status"]=="stop"or decision==SKIP,
                        malformed=first["status"]=="invalid",
                        unmatched=first["status"]=="search" and not first["uid"],publisher=row["new_doc"],
                        different=first["checksum"]!=row["checksum"],different_question=first["query"]!=comparator["query"],
                        new_verified=row["new_doc"]and result["accepted"],switch=decision=="switch",skip=decision==SKIP,
                        retained=decision==EXPERIENCE,exact_prior=prior_same if t in options else None,
                        edited_issue=bool(row["amended"]and row["uid"]==calendar(t,B,i)["doc"]),p=posterior))
    assert len(pending)==107*len(SEEDS)*len(PANELS)
    return pending


def freeze():
    if not BOUND.exists():
        start=monotonic()
        for seed in SEEDS:weights_for(seed)
        for mode in MODES_:complete(mode)
        rows=assemble()
        publish(BOUND,dict(spec=conditions(),rows=rows,seconds=monotonic()-start,utc=utc()))
    z=read(BOUND)
    assert z["spec"]==conditions()
    return z["rows"]


def join_credits(rows):
    earlier=read(er.SUMMARY)
    old=WIRES/"by_origin.csv"
    assert sha(old)==earlier["files"]["by_origin"]
    cached_rewards={}
    with old.open()as f:
        for a in csv.DictReader(f):
            if not a["value"]:continue
            key_=a["id"],int(a["seed"]),a["article"],a["checksum"]
            value=float(a["value"])
            if key_ in cached_rewards:assert cached_rewards[key_]==value
            cached_rewards[key_]=value
    allowed=registered()["use_labels"]
    labels={}
    result=[]
    for r in rows:
        value=None
        t,i=r["task"],r["i"]
        origin=r["id"],r["seed"],r["article"],r["passage"]
        if t in allowed:
            if origin not in cached_rewards:
                assert r["method"]!=EXPERIENCE
                if t not in labels:labels[t]=raw(t,B)
                prior=data(t,B)["p"][SEEDS.index(r["seed"]),i]
                cached_rewards[origin]=float(one_reward(prior,np.asarray(r["p"]),labels[t][i]))
            value=cached_rewards[origin]
            if r["fallback"]:assert value==0.
        else:assert r["p"]==[]
        result.append({k:v for k,v in r.items()if k!="p"}|dict(value=value))
    return result


def grid(rows,allowed):
    observed={(r["task"],r["i"],r["arm"],r["seed"]):r for r in rows}
    assert len(observed)==len(rows)
    z={}
    for t in TASKS:
        n=len(phases(t,B))
        for m,v in PANELS:
            name=m+"_"+v
            keys=(*FIELDS,"value")if t in allowed else tuple(k for k in FIELDS if k!="exact_prior")
            z[t,name]={k:np.array([[observed[t,i,name,b][k]for b in SEEDS]for i in range(n)],float)for k in keys}
            g=z[t,name]
            assert all(np.isfinite(x).all()for x in g.values())
            assert np.array_equal(g["stopped"]+g["malformed"]+g["unmatched"],g["fallback"])
            assert np.array_equal(g["retained"]+g["switch"]+g["fallback"],np.ones((n,len(SEEDS))))
            assert np.array_equal(g["accepted"],g["quoted"]*g["agrees"])
            assert np.all(g["publisher"]==g["edited_issue"])
            if t in allowed:assert np.all(g["fallback"]<=g["exact_prior"])
            if v==EXPERIENCE:assert not(g["different"]+g["switch"]+g["skip"]).any()
            if m in ("auto",BASIC)and v!=TRAINED_CHOICE:
                assert np.ptp(g["accepted"],axis=1).max()==0
    return z


def summarize(z,allowed,n=er.DRAWS):
    items=tuple(k for k in FIELDS if k!="exact_prior")
    with patch.multiple(er,CELLS=PANELS,ITEMS=items,REFERENCE=MAIN,EDIT=TRAINED_CHOICE,OFF=EXPERIENCE):
        means=er.metrics(z,allowed)
        diffs=er.tests(z,allowed,n)
        for r in means:
            eligible=r["task"]in allowed
            a=z[r["task"],r["arm"]]["exact_prior"].mean(0)if eligible else None
            r.update(exact_prior=float(a.mean())if eligible else None,exact_prior_sd=float(a.std(ddof=1))if eligible else None)
        for mode in (COLD_CHOICE,EXPERIENCE):
            ref,ctrl=ADD+"_"+mode,"auto_"+mode
            with patch.object(er,"REFERENCE",ref):
                diffs.extend(x for x in er.tests(z,allowed,n)if x["arm"]==ref and x["control"]==ctrl)
    assert len(set((x["arm"],x["control"],x["block"],x["task"],x["metric"])for x in diffs))==len(diffs)
    return means,diffs


def controls(means):
    p=WIRES/"metrics.csv"
    assert sha(p)==read(er.SUMMARY)["files"]["metrics"]
    with p.open()as f:previous={(x["task"],x["arm"]):x for x in csv.DictReader(f)}
    n=0
    for r in means:
        if not r["arm"].endswith("_"+EXPERIENCE):continue
        old=previous[r["task"],r["arm"].rsplit("_",1)[0]+"_"+EDIT]
        assert int(old["n"])==r["n"]
        for key_ in ("accepted","quoted","agrees","publisher","new_verified","fallback","value"):
            if not old[key_]:assert r[key_]is None
            else:np.testing.assert_allclose(float(old[key_]),r[key_],atol=1e-12,rtol=0.)
        n+=1
    assert n==len(MODEL_NAMES)*len(er.GROUPS)
    return n


def probe_matches():
    # Use the exact operational inventory, pre-existing mismatch flag and unchanged answer verifier.
    hits=SEARCH/"rank_probe.csv"
    assert sha(hits)==checked_pages()["rank_check"]
    with hits.open()as f:
        mismatch={(x["id"],x["query"])for x in csv.DictReader(f)if x["edited"]==x["mismatch"]=="True"}
    items=[]
    with expanded():
        for mode in MODES_:
            s=stage_(mode)
            lookup=complete(mode)
            for opt in prepare_(mode)["rows"]:
                key_=opt["id"],opt["route"]
                if key_ not in mismatch:continue
                old=top_rows(s)[key_]
                assert old["kind"]in ("radar_change","observed_interval")and old["amended"]
                start,now=info(old,lookup),info(opt,lookup)
                items.append(dict(group=mode,id=key_[0],route=key_[1],seed=opt["chooser_seed"],task=opt["task"],
                      before=old["kind"],after=opt["kind"],decision=opt["choice"],new_issue=opt["new_doc"],
                      old_verified=start["accepted"],current_verified=now["accepted"],
                      change=int(now["accepted"])-int(start["accepted"])))
    assert len([x for x in items if x["group"]!=DYNAMIC])==len(mismatch)
    return items


def dry():
    rng=np.random.default_rng(SEED)
    rows=[]
    allowed=[TASKS[0]]
    for t,i in queries(B):
        for m,v in PANELS:
            for seed in SEEDS:
                pos=bool(i%2)if m in ("auto",BASIC)else bool(rng.integers(2))
                row={k:False for k in FIELDS}
                row.update(task=t,i=i,seed=seed,arm=m+"_"+v,accepted=pos,quoted=pos,agrees=pos,
                           retained=True,exact_prior=False if t in allowed else None,
                           value=(float(pos)*.01)if t in allowed else None)
                rows.append(row)
    means,pairs=summarize(grid(rows,allowed),allowed,32)
    assert len(means)==len(PANELS)*len(er.GROUPS)
    assert all((r["value"]is None)==(r["task"]not in allowed)for r in means)
    assert all(r["metric"]=="accepted"or r["task"]in allowed for r in pairs)
    assert any(r["arm"]==MAIN and r["control"]=="auto_"+TRAINED_CHOICE for r in pairs)
    return len(means),len(pairs)


def report(verify=False):
    assert BOUND.exists()and read(BOUND)["spec"]==conditions()
    if verify:assert CLOSED.exists()
    if not CLOSED.exists():
        t0=monotonic()
        allowed=registered()["use_labels"]
        cases=join_credits(freeze())
        z=grid(cases,allowed)
        stats_,pairs=summarize(z,allowed)
        count=controls(stats_)
        files=dict(metrics=stats_,paired=pairs,outcomes=cases,mismatch=probe_matches())
        hashes={k:table(SEARCH/(k+".csv"),v)for k,v in files.items()}
        publish(CLOSED,dict(inputs=sha(BOUND),files=hashes,reproduced=count,utc=utc(),seconds=monotonic()-t0,
                limits="Training only. A verified answer need not improve a forecast. Same reader, different cost "
                  "for metadata. Only the preflight-eligible task supplies prediction rewards. Paired intervals "
                  "and pooled exact tests are descriptive. No filtering by whether a result was opened."))
    note=read(CLOSED)
    assert note["inputs"]==sha(BOUND)
    for k,h in note["files"].items():assert sha(SEARCH/(k+".csv"))==h
    return note["utc"]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("dry","freeze","report","verify"))
    args=p.parse_args()
    with lock_("summary"):
        if args.mode=="dry":print(dry())
        elif args.mode=="freeze":print(len(freeze()))
        else:print(report(args.mode=="verify"))
