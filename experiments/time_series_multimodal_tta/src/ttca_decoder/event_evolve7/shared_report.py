"""Separate answerability of one's own request from evidence for a common forecast target."""
from shared_reader import *
import dated_report as old_time
import training_effects as motion
from training_effects import er,ROUTINE

CONTRACT_=NEUTRAL/"evaluation.json"
PREVIEW_=NEUTRAL/"predictions.json"
REPORT_=NEUTRAL/"evaluation_done.json"
TARGETS_=(ROUTINE,)+AUTHORS
COLUMNS=("accepted","quoted","agrees","own","own_direct","own_quote","own_only","common_only",
       "fallback","stopped","malformed","unmatched","changed_article","changed_passage","change_query","change_topic")
TESTS_=tuple((g,ref)for g in AUTHORS for ref in (ROUTINE,"auto")if g!=ref)+(
                     (COMMON,SHAM),(COMMON,RAW),(SHAM,RAW),(COMMON,BASIC))


@lru_cache(maxsize=2)
def contract_common(create=False):
    design_shared()
    spec=dict(plan=sha(STUDY),code=sha(Path(__file__)),sources=[sha(HERE/(x+".py"))for x in
      ("shared_reader","shared_fit","training_effects","dated_report","stable_report","edition_report")],
      engine=sha(Path(motion.ev.__file__)),evaluation=list(AUTHORS),references=[list(p)for p in TESTS_],
      permitted=registered()["use_labels"],seeds=list(SEEDS),calendar=er.CALENDAR,blocks=list(er.LENGTHS),
      repetitions=er.DRAWS,criteria="The common question is identical for every author. Compare supported "
         "answers under the common task and each agent's own query. Equal tasks and pooled. No dropping "
         "failed or invalid requests. Brier loss reduction and argmax classification effects are additional "
         "descriptive diagnostics on the previously permitted training series only, with the full prior, "
         "automatic and other controls. Paired calendar bands and McNemar across majority votes. Not for "
         "choosing methods. Do not re-evaluate the historical assessment or paper test.")
    if not CONTRACT_.exists():
        assert create and not NEW_SIDES.exists()and not PREVIEW_.exists()
        publish(CONTRACT_,dict(spec=spec,utc=utc()))
    assert read(CONTRACT_)["spec"]==spec
    return spec


def signature_common():
    contract_common()
    return dict(registered=sha(CONTRACT_),preferences=sha(NEW_SIDES),fitted=sha(LEARNED),generated=sha(SENT),
        controls=sha(old_time.COMPLETE_ON),original=sha(old_time.FROZEN_ON),past=sha(motion.DONE),plan=sha(ASSIGNMENT),
        replies=[sha(shared_file(AUDIT_SET,j))for j in JOBS])


def matched_():
    old_time.report_dated(True)
    motion.audit(True)
    controls={(r["id"],r["seed"],r["arm"]):r for r in old_time.fixed_()if r["arm"]in CONTROLS}
    panel={(x["id"],x["route"]):x for x in plan_shared()["records"]}
    known=finished_shared()
    allowed=contract_common()["permitted"]
    positions=material_()["slots"]
    result=[];consistency={}
    with expanded():
        for t,i in queries(B):
            z=data(t,B)
            uid=str(z["ids"][i])
            context_=positions[uid]
            assert context_["last"]<context_["cut"]==z["times"][i]
            for j,b in enumerate(SEEDS):
                by={g:panel[uid,new_tag(g,b)if g not in ("auto",BASIC)else g]for g in AUTHORS}
                base=by[RAW]
                for g,r in by.items():
                    assert r["task"]==t and r["i"]==i and r["stage"]==B
                    if g not in ("auto",BASIC):
                        assert r["prefix"]==context_["history"]and r["latest"]==context_["last"]
                    assert r["cut"]==context_["cut"]and r["end"]==z["end"][i]
                    if r["uid"]:assert valid(detail(r["uid"]),PLACES[t],r["cut"],r["end"])
                    own=info(r,known)
                    blind=info(dict(r,keys=r["objective_keys"]),known)
                    assert consistency.setdefault(identity(r),blind)==blind
                    fallback=not r["uid"]
                    p0=[];pred=[];same=None
                    if t in allowed:
                        p0=z["p"][j,i].tolist()
                        pred=update(z["p"][j,i],r,known).tolist()
                        same=pred==p0
                        assert abs(sum(pred)-1.)<1.e-8 and (not fallback or same)
                    if g in CONTROLS:
                        previous=controls[uid,b,g]
                        assert (previous["article"],previous["passage"])==(r["uid"],r["checksum"])
                        assert previous["p"]==pred and previous["accepted"]==own["accepted"]
                    result.append(dict(task=t,id=uid,i=i,seed=b,arm=g,article=r["uid"],passage=r["checksum"],
                      accepted=blind["accepted"],agrees=blind["agrees"],quoted=blind["quoted"],own=own["accepted"],
                      own_direct=own["agrees"],own_quote=own["quoted"],common_only=blind["accepted"]and not own["accepted"],
                      own_only=own["accepted"]and not blind["accepted"],fallback=fallback,
                      stopped=r["status"]=="stop",malformed=r["status"]=="invalid",
                      unmatched=r["status"]=="search"and fallback,changed_article=r["uid"]!=base["uid"],
                      changed_passage=identity(r)!=identity(base),change_query=r["query"]!=base["query"],
                      change_topic=r["topic"]!=base["topic"],exact_prior=same,prior=p0,p=pred))
    assert len(result)==len({(r["id"],r["seed"],r["arm"])for r in result})==107*len(SEEDS)*len(AUTHORS)
    return result


def frozen_():
    if not PREVIEW_.exists():
        started=monotonic()
        data_=matched_()
        publish(PREVIEW_,dict(spec=signature_common(),rows=data_,utc=utc(),seconds=monotonic()-started))
    v=read(PREVIEW_)
    assert v["spec"]==signature_common()
    return v["rows"]


def summarize_shared(rows,allowed,reps=er.DRAWS):
    # Same four matched controls as in the original dated study. No selection across blocks.
    with patch.multiple(old_time,METHODS=AUTHORS,DIMENSIONS=COLUMNS,AFFIRM=COMMON,CHECK=SHAM):
        mean,tests=old_time.summarize(rows,allowed,reps)
        own_rows=[dict(x,accepted=x["own"],agrees=x["own_direct"],quoted=x["own_quote"])for x in rows]
        own_tests=old_time.summarize(own_rows,allowed,reps)[1]
    tests.extend(dict(x,metric="own")for x in own_tests if x["metric"]=="accepted")
    return mean,tests


def forecast_changes(out,t,p,y,n):
    with patch.multiple(motion,ORDER=TARGETS_,competing=lambda:list(TESTS_)):
        dates={task:data(task,B)["dates"].tolist()for task in TASKS}
        for block in er.LENGTHS:
            weights=er.time_blocks(dates,er.CALENDAR,block,n)
            motion.summarize_motion(out,t,p,y,weights[t],block)

def tables_shared():
    samples=frozen_()
    allowed=contract_common()["permitted"]
    answers={t:raw(t,B)for t in allowed}
    ref={}
    for x in samples:
        t=x["task"]
        value=None
        if t in allowed:
            old=np.array(x["prior"])
            prob=np.array(x["p"])
            k=t,x["i"],x["seed"]
            y=answers[t][x["i"]]
            value=float(one_reward(old,prob,y))
            if x["exact_prior"]:assert value==0.
            arr=ref.setdefault(k,{ROUTINE:old})
            np.testing.assert_array_equal(arr[ROUTINE],old)
            arr[x["arm"]]=prob
        else:assert x["prior"]==x["p"]==[]and x["exact_prior"]is None
        x["value"]=value
    cleaned=[{k:v for k,v in x.items()if k not in ("p","prior")}for x in samples]
    means,pairs=summarize_shared(cleaned,allowed)
    table_path=CALRUN/"metrics.csv"
    assert sha(table_path)==read(old_time.COMPLETE_ON)["files"]["metrics"]
    with table_path.open()as f:old={(x["task"],x["arm"]):x for x in csv.DictReader(f)}
    count=0
    for line in means:
        if line["arm"]in CONTROLS:
            earlier_=old[line["task"],line["arm"]]
            for k in ("accepted","value","exact_prior","fallback","malformed"):
                z=line["own"if k=="accepted"else k]
                if z is None:assert earlier_[k]==""
                else:np.testing.assert_allclose(float(earlier_[k]),z,atol=1.e-12,rtol=0)
            count+=1
    assert count==len(CONTROLS)*len(er.GROUPS)
    prediction=defaultdict(list)
    for t in allowed:
        n=len(answers[t])
        array=np.array([[[ref[t,i,b][g]for i in range(n)]for b in SEEDS]for g in TARGETS_])
        forecast_changes(prediction,t,array,answers[t],er.DRAWS)
    check={(r["task"],r["arm"]):r["brier"]for r in prediction["metrics"]}
    for line in means:
        t=line["task"]
        if t in allowed:
            np.testing.assert_allclose(check[t,ROUTINE]-check[t,line["arm"]],line["value"],atol=1e-12,rtol=0)
    return dict(metrics=means,paired=pairs,outcomes=cleaned,
              **{"forecast_"+k:v for k,v in prediction.items()}),count


def report_shared(verify=False):
    assert PREVIEW_.exists() and read(PREVIEW_)["spec"]==signature_common()
    if verify:assert REPORT_.exists()
    if not REPORT_.exists():
        start=monotonic()
        result,count=tables_shared()
        files={k:table(NEUTRAL/(k+".csv"),v)for k,v in result.items()}
        publish(REPORT_,dict(source=sha(PREVIEW_),matched=count,files=files,utc=utc(),seconds=monotonic()-start))
    receipt=read(REPORT_)
    assert receipt["source"]==sha(PREVIEW_)
    for k,v in receipt["files"].items():assert sha(NEUTRAL/(k+".csv"))==v
    return receipt["utc"]


def test_common():
    rng=np.random.default_rng(SEED)
    ref=TASKS[0]
    rows=[]
    for t,i in queries(B):
        for b in SEEDS:
            for g in AUTHORS:
                ok=g==COMMON
                tag={k:False for k in COLUMNS}
                tag.update(task=t,i=i,arm=g,seed=b,value=float(ok),exact_prior=False,accepted=ok,
                         quoted=ok,agrees=ok,own=not ok,own_direct=not ok,own_quote=not ok)
                rows.append(tag)
    m,p=summarize_shared(rows,[ref],32)
    assert len(m)==len(er.GROUPS)*len(AUTHORS)
    for k in ("own","accepted"):
        x=[r for r in p if r["arm"]==COMMON and r["control"]==SHAM and r["metric"]==k and r["task"]=="equal7"]
        assert len(x)==len(er.LENGTHS)and all(v["gain"]==(-1 if k=="own"else 1)for v in x)
    n=len(phases(ref,B))
    a=rng.uniform(.01,1.,(len(TARGETS_),len(SEEDS),n,2))
    a[1]=a[0]
    out=defaultdict(list)
    forecast_changes(out,ref,a/a.sum(-1,keepdims=True),np.arange(n)%2,32)
    assert len(out["metrics"])==len(TARGETS_)
    assert len(out["paired"])==len(TESTS_)*len(er.LENGTHS)
    assert [v["moved"]for v in out["changes"]if v["arm"]==COMMON and v["reference"]==ROUTINE]==[0]
    return len(m),len(p),len(out["paired"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("command",choices=("test","register","freeze","report","verify"))
    cmd=parser.parse_args().command
    with locked_task("feedback_report"):
        if cmd=="test":print(test_common())
        elif cmd=="register":print(contract_common(True)["permitted"])
        elif cmd=="freeze":print(len(frozen_()))
        else:print(report_shared(cmd=="verify"))
