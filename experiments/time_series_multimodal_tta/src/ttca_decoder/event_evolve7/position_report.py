"""Effects of heading order on reading and prediction. Training diagnostics only."""
from position_read import *
import fresh_report as lag_report
import edition_report as er
from scores import correct_test

SELECTED_READINGS=RESP/"locked.json"
CLOSE=RESP/"complete.json"
FLAG=("accepted","agrees","quoted","fallback","skipped","malformed","changed_article","first_hit","disagree")
TOP_ONLY="top"
PANEL=[(g,opener,v)for g in MODEL_NAMES for opener in CHOOSERS for v in ORIENTATIONS]
ARMS_=tuple("_".join(c)for c in PANEL)+tuple(g+"_top"for g in MODEL_NAMES)


def chose(before,after,first):
    if before["article"]==after["article"]:
        assert before["passage"]==after["passage"]
        return before
    return first


def versions():
    design_()
    return dict(plan=sha(REGULATIONS),labels="previously allowed second training only",training=sha(opening.BOUND),
        readings=sha(WORK),bank=[sha(rotated_file(j))for j in JOBS],scenario=sha(COMPLETED),
        code=sha(Path(__file__)),prior=sha(lag_report.CHECKED),sample=list(ARMS_),blocks=list(er.LENGTHS),draws=er.DRAWS)


def records_locked():
    opening.report(True)
    lag_report.evaluate(True)
    allowed=registered()["use_labels"]
    baseline={(r["arm"],r["id"],r["seed"]):r for r in read(opening.BOUND)["rows"]}
    rotated={(a["id"],a["route"],a["chooser_seed"]):a for a in prepare_rotated()["records"]}
    bank=final_shifted()
    out=[]
    with expanded():
        for t,i in queries(B):
            inp=data(t,B)
            uid=str(inp["ids"][i])
            for g in MODEL_NAMES:
                for j,b in enumerate(SEEDS):
                    origin=baseline[g+"_top",uid,b]
                    def append_item(rec,method,side,disagree,other):
                        post=rec["p"];exact=None
                        if t in allowed:
                            exact=post==inp["p"][j,i].tolist()
                            if rec["fallback"]:assert exact
                            assert abs(sum(post)-1.)<1e-9
                        else:assert not post
                        assert rec["fallback"]==(not rec["article"])
                        tag=g+"_top"if method==TOP_ONLY else "_".join((g,method,side))
                        out.append(dict(task=t,id=uid,i=i,arm=tag,seed=b,article=rec["article"],passage=rec["passage"],
                           author=g,opener=method,side=side,accepted=rec["accepted"],agrees=rec["agrees"],
                           quoted=rec["quoted"],fallback=rec["fallback"],skipped=rec["skip"],disagree=disagree,
                           malformed=origin["malformed"],first_hit=bool(origin["article"]and rec["article"]==origin["article"]),
                           changed_article=rec["article"]!=other["article"],exact_prior=exact,p=post))
                    append_item(origin,TOP_ONLY,TOP_ONLY,False,origin)
                    for chooser in CHOOSERS:
                        before=baseline[g+"_"+chooser,uid,b]
                        tag=opening.agent(g,b)
                        x=rotated[uid,tag,b if chooser==TRAINED_CHOICE else None]
                        assert x["id"]==uid and x["cut"]==int(inp["times"][i])and x["end"]==int(inp["end"][i])
                        if x["uid"]:assert valid(detail(x["uid"]),PLACES[t],x["cut"],x["end"])
                        delta=before["article"]!=x["uid"]
                        assert delta!=x["unchanged"]
                        if not delta:
                            after=before
                        else:
                            v=info(x,bank)
                            prob=update(inp["p"][j,i],x,bank).tolist()if t in allowed else []
                            after=dict(article=x["uid"],passage=x["checksum"],fallback=not x["uid"],p=prob,
                              skip=x["choice"]==SKIP,accepted=v["accepted"],quoted=v["quoted"],agrees=v["agrees"])
                        agreed=chose(before,after,origin)
                        assert agreed==chose(after,before,origin)
                        for name,z in zip(ORIENTATIONS,(before,after,agreed),strict=True):
                            append_item(z,chooser,name,delta,before)
    assert len(out)==107*len(ARMS_)*len(SEEDS)
    return out


def seal_rotated():
    if not SELECTED_READINGS.exists():
        started=monotonic()
        rows=records_locked()
        publish(SELECTED_READINGS,dict(spec=versions(),rows=rows,seconds=monotonic()-started,utc=utc()))
    saved=read(SELECTED_READINGS)
    assert saved["spec"]==versions()
    return saved["rows"]


def merge_old(records,eligible):
    lookup={}
    def key_(r):return r["id"],int(r["seed"]),r["article"],r["passage"]
    for path,record in ((SEARCH/"outcomes.csv",opening.CLOSED),(fq.DRIFT/"outcomes.csv",lag_report.CHECKED)):
        assert sha(path)==read(record)["files"][path.stem]
        with path.open()as f:
            for r in csv.DictReader(f):
                if not r["value"]:continue
                k=key_(r)
                assert k not in lookup or lookup[k]==float(r["value"])
                lookup[k]=float(r["value"])
    output=[];truth={};log={}
    for r in records:
        k=key_(r)
        t,i=r["task"],r["i"]
        utility=None
        if t in eligible:
            n=SEEDS.index(r["seed"])
            p=np.asarray(r["p"])
            if k not in lookup:
                assert r["side"]=="rotated"and r["disagree"]
                if t not in truth:truth[t]=raw(t,B)
                lookup[k]=float(one_reward(data(t,B)["p"][n,i],p,truth[t][i]))
            utility=lookup[k]
            log[t,r["arm"],r["seed"],i]=p
            if r["exact_prior"]:assert utility==0.
        else:assert not r["p"]
        output.append({k:v for k,v in r.items()if k!="p"}|dict(value=utility))
    return output,log


def pairs_():
    for g in MODEL_NAMES:
        for chooser in CHOOSERS:
            before,later,agreed=("_".join((g,chooser,v))for v in ORIENTATIONS)
            yield later,before
            yield agreed,before
            yield agreed,later
            yield agreed,g+"_top"
        yield g+"_policy_both",g+"_preview_both"
    yield ADD+"_policy_both","auto_policy_both"


def tensors_(rows,eligible):
    x={(r["task"],r["arm"],r["seed"],r["i"]):r for r in rows}
    assert len(x)==len(rows)
    z={}
    for t in TASKS:
        fields=(*FLAG,"value","exact_prior")if t in eligible else FLAG
        for name in ARMS_:
            z[t,name]={k:np.array([[x[t,name,b,i][k]for b in SEEDS]for i in range(len(phases(t,B)))],float)
                        for k in fields}
            d=z[t,name]
            assert all(np.isfinite(v).all()for v in d.values())
            assert (d["accepted"]==d["agrees"]*d["quoted"]).all()
    return z


def movement(z,probs,eligible):
    output=[]
    for t in eligible:
        series=lambda g:np.array([[probs[t,g,b,i]for i in range(len(phases(t,B)))]for b in SEEDS])
        for a,b in pairs_():
            x,y=series(a),series(b)
            changed=np.any(x!=y,axis=2)
            k=x.shape[-1]
            d=z[t,a]["value"]-z[t,b]["value"]
            assert not (d[~changed.T]!=0.).any()
            cp,cq=x.argmax(-1),y.argmax(-1)
            output.append(dict(task=t,arm=a,reference=b,origins=x.shape[1],assigned=d.size,
                different=int(changed.sum()),unchanged=int((~changed).sum()),class_move=int((cp!=cq).sum()),
                vote_move=int((vote(cp,k)!=vote(cq,k)).sum()),better=int((d>0).sum()),worse=int((d<0).sum()),
                tie=int((d==0).sum()),gain=float(d.mean())))
    return output


def paired_(z,allowed,reps=er.DRAWS):
    dates={t:data(t,B)["dates"].tolist()for t in TASKS}
    result=[]
    for block in er.LENGTHS:
        weights=er.time_blocks(dates,er.CALENDAR,block,reps)
        for a,b in pairs_():
            for what,groups in (("accepted",er.GROUPS),("value",allowed)):
                change={t:z[t,a][what]-z[t,b][what]for t in TASKS if what=="accepted"or t in allowed}
                boot={k:weights[k]@v.mean(1)for k,v in change.items()}
                for t in groups:
                    units=er.subset(t)
                    n=sum(len(change[u])for u in units)
                    if t=="pooled":sim=sum(boot.values())/n
                    else:sim=np.mean([boot[k]/len(change[k])for k in units],axis=0)
                    effect=er.average(change,t)
                    np.testing.assert_allclose(sim[0],effect.mean(),atol=1.e-12)
                    lo,hi=np.quantile(sim[1:],[.025,.975])
                    test=dict(fixes=None,harms=None,mcnemar_p=None)
                    if what=="accepted":
                        def majority(k):
                            return np.concatenate([z[u,k][what]for u in units]).sum(1)>=2
                        test=correct_test(majority(a),majority(b))
                    result.append(dict(task=t,metric=what,arm=a,reference=b,n=n,block=block,gain=float(sim[0]),
                        low=float(lo),high=float(hi),sd=float(effect.std(ddof=1)),**test))
    return result


def verify_old(means):
    file=SEARCH/"metrics.csv"
    assert sha(file)==read(opening.CLOSED)["files"]["metrics"]
    with file.open()as f:prev={(r["task"],r["arm"]):r for r in csv.DictReader(f)}
    controls=0
    for r in means:
        old=prev.get((r["task"],r["arm"].removesuffix("_original")))
        if not old:continue
        for k in ("accepted","quoted","value","fallback","exact_prior"):
            if r[k]is None:assert old[k]==""
            else:np.testing.assert_allclose(r[k],float(old[k]),atol=1e-12,rtol=0)
        controls+=1
    assert controls==len(prev)
    return controls


def synthetic_():
    rng=np.random.default_rng(SEED)
    allowed=TASKS[:1]
    z={}
    for t in TASKS:
        for name in ARMS_:
            d={k:np.zeros((len(phases(t,B)),len(SEEDS)))for k in FLAG}
            d["accepted"]=(rng.random(d["accepted"].shape)>.5).astype(float)
            if t in allowed:d["value"]=d["accepted"]*.02
            z[t,name]=d
    first=dict(article="A",passage="test")
    other=dict(article="B",passage="test")
    assert chose(first,other,None)is None and chose(first,dict(first),None)==first
    assert len(list(pairs_()))==len(set(pairs_()))
    return len(paired_(z,allowed,32))


def summarize_shift(verify=False):
    assert SELECTED_READINGS.exists()and read(SELECTED_READINGS)["spec"]==versions()
    if verify:assert CLOSE.exists()
    if not CLOSE.exists():
        t0=monotonic()
        allowed=registered()["use_labels"]
        records,details=merge_old(seal_rotated(),allowed)
        z=tensors_(records,allowed)
        with patch.multiple(lag_report.srp,TREAT=ARMS_,DIMS=FLAG):
            averages=lag_report.srp.diagnostic(z,allowed)
        n=verify_old(averages)
        out=dict(metrics=averages,paired=paired_(z,allowed),changes=movement(z,details,allowed),outcomes=records)
        files={k:table(RESP/(k+".csv"),v)for k,v in out.items()}
        publish(CLOSE,dict(spec=sha(SELECTED_READINGS),files=files,confirmed=n,utc=utc(),seconds=monotonic()-t0,
                    note="Retrospective training diagnostic only. Exact tests on majority answer verification. "
                    "Use probability and class movement to interpret variation, not to select any arm."))
    rec=read(CLOSE)
    assert rec["spec"]==sha(SELECTED_READINGS)
    for k,h in rec["files"].items():assert sha(RESP/(k+".csv"))==h
    return rec["utc"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("phase",choices=("dry","freeze","report","verify"))
    args=cli.parse_args()
    with exclusive_("evaluation"):
        if args.phase=="dry":print(synthetic_())
        elif args.phase=="freeze":print(len(seal_rotated()))
        else:print(summarize_shift(args.phase=="verify"))
