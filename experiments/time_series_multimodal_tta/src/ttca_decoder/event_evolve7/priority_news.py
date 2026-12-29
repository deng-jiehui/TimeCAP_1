"""When the same two training questions disagree, isolate the priority given to the resolved forecast."""
from retrieval_infer import *
import retrieval_train as rt
import ast,csv

PRIORITY="priority"
REPLAY=RUN/"outcome_priority"
LAW=REPLAY/"rule.json"
SIGNED=REPLAY/"train.json"
DECODED=REPLAY/"generate.json"
SECOND="second"


def opposition(a,b):
    # No cutoff learned on a later segment. Require strict disagreement in all three paired training seeds.
    if not a["impact"] or not b["impact"]:return False
    first=np.asarray(ast.literal_eval(a["by_seed"]),float)
    second=np.asarray(ast.literal_eval(b["by_seed"]),float)
    assert first.shape==second.shape==(len(SEEDS),)
    return bool(np.all(first<second))


def assignment_flip(phase,seed):
    table_={(a["id"],a["route"]):a for a in csv.DictReader((CREDITS/phase/"assignments.csv").open())}
    pairs=pair_for(phase,PRIZE,seed)
    eligible=[]
    for j,a in enumerate(pairs):
        if a["objective"]!="relevance" or a["task"]not in scope():continue
        best=table_[a["id"],a["positive"]]
        worst=table_[a["id"],a["negative"]]
        assert (a["preferred"],a["rejected"])==(best["raw"],worst["raw"])
        assert float(best["relevance"])>float(worst["relevance"])
        eligible.append(dict(seed=seed,id=a["id"],index=j,better=a["positive"],worse=a["negative"],
                   difference=float(best["impact"])-float(worst["impact"]),reverse=opposition(best,worst)))
    return eligible


def register():
    first=assignment_flip("first",SEEDS[0])
    spec=dict(training=sha(BALLOTS),initial=sha(weights_ready("first")),program=sha(Path(__file__)),
          seed=SEED,seeds=list(SEEDS),qualification=list(scope()),example=first,
          decision="Use exactly the first impact checkpoint for each seed and the same second on-policy pairs "
           "in the same order. Reverse only the relevance preference whose quoted winner, on that same pair, "
           "had strictly smaller realized Brier improvement for all three base seeds. Do not replace any pair. "
           "All other questions, objectives, costs and hyperparameters match the ordinary on-policy run.",
          analysis="Secondary single directional intervention. Compare priority versus impact; no method selection.")
    if not LAW.exists():
        assert not preference_file(SECOND).exists() and not PLAN.exists()
        assert any(a["reverse"] for a in first)
        publish(LAW,dict(spec=spec,utc=utc()))
    assert read(LAW)["spec"]==spec
    return sha(LAW)


def path(seed):
    return REPLAY/f"{PRIORITY}_r{RANK}_lr2e4_b{BATCH}_s{seed}.pt"


def verify():
    note=read(SIGNED)
    assert note["rule"]==register() and note["input"]==sha(weights_ready(SECOND))
    assert note["pairs"]==sha(preference_file(SECOND))
    for seed in SEEDS:
        p=path(seed)
        info=p.with_suffix(".json")
        assert sha(info)==note["checkpoints"][p.name] and read(info)["weights"]==sha(p)
        assert read(info)["spec"]["source"]==sha(checkpoint("first",PRIZE,seed))
        assert read(info)["spec"]["n"]==read(checkpoint(SECOND,PRIZE,seed).with_suffix(".json"))["spec"]["n"]
    return note["flips"]


def train_priority(physical):
    t0=monotonic()
    if SIGNED.exists():return verify()
    rule=register()
    assert not SEAL.exists() and not FINAL.exists()
    verify_training(SECOND)
    jobs,groups=training_set(SECOND)
    flips={b:assignment_flip(SECOND,b)for b in SEEDS}
    assert any(x["reverse"] for v in flips.values() for x in v)
    hardware(physical)  # ustc physical 0/1 -> logical 2/3. No other device may load 9B.
    llm=Model(REPLAY/"optimization.sqlite",physical)
    llm.model.requires_grad_(False)
    notes={}
    try:
        # No additional forward passes to re-create completed training examples.
        assert (weights_ready(SECOND).parent/"features.json").exists()
        features=capture_saved(llm,SECOND,jobs)
        for b in SEEDS:
            pairs,order=groups[PRIZE,b]
            changed={x["index"]for x in flips[b]if x["reverse"]}
            training=[pair[::-1] if j in changed else pair for j,pair in enumerate(pairs)]
            assert all(order[j]=="relevance" for j in changed)
            assert [sorted(v)for v in training]==[sorted(v)for v in pairs]
            p=path(b)
            if changed:
                with patch.object(rt,"checkpoint",lambda s,k,seed:path(seed)), \
                     patch.object(rt,"starting",lambda s,k,seed:checkpoint("first",PRIZE,seed)):
                    fit(llm,SECOND,PRIORITY,b,training,order,features,jobs)
            else:
                # A zero-intervention seed is exactly the completed impact checkpoint.
                prior=checkpoint(SECOND,PRIZE,b)
                for org,dst in ((prior,p),(prior.with_suffix(".json"),p.with_suffix(".json"))):
                    if not dst.exists():os.link(org,dst)
                    assert sha(org)==sha(dst)
            notes[p.name]=sha(p.with_suffix(".json"))
    finally:llm.close()
    publish(SIGNED,dict(rule=rule,flips=flips,checkpoints=notes,input=sha(weights_ready(SECOND)),
         pairs=sha(preference_file(SECOND)),device=llm.device,seconds=monotonic()-t0,utc=utc()))
    return verify()


def decode_priority(physical):
    assert PLAN.exists() and not SEAL.exists()
    from topic_factor import plan
    verify()
    info=dict(rule=sha(LAW),training=sha(SIGNED),assignment=plan(),stage="later")
    if not DECODED.exists():
        t0=monotonic()
        ensure("later",PRIZE)
        db=REPLAY/"priority.sqlite"
        todo=[s for s in SEEDS if sha(path(s))!=sha(checkpoint(SECOND,PRIZE,s))]
        assert todo
        hardware(physical)  # As in the main study, verified physical RTX 3090 0/1 only.
        llm=Model(db,physical)
        llm.model.requires_grad_(False)
        rows=[]
        try:
            for seed in SEEDS:
                tag=new_tag(PRIORITY,seed)
                code_=sha(path(seed))
                if seed in todo:
                    net=llm.model
                    adapter=load_adapter(net,path(seed)).eval()
                    with updated(),intercept(net,adapter),patch.object(llm,"key",lambda q,n:coded(code_,q,n)):
                        out=write(llm,"later",tag,REPLAY/(tag+".json"),signature=dict(info,weights=code_))
                    del adapter
                else:
                    ref=new_tag(PRIZE,seed)
                    group=fetch_rows(SELECTED/"later"/(ref+".json"),"later",ref,signature_for("later",PRIZE,seed))
                    out=[dict(x,tag=tag) for x in group]
                rows.extend([x|dict(seed=seed,mode=PRIORITY,operation="whole"if seed in todo else "reuse")for x in out])
                print(utc(),seed,Counter(x["status"] for x in out),flush=True)
        finally:llm.close()
        with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as c:
            work=c.execute("select count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
        publish(DECODED,dict(spec=info,rows=rows,device=llm.device,work=work,seconds=monotonic()-t0,utc=utc()))
    return len(verify_decoded())


def verify_decoded():
    from topic_factor import plan,same_prompt
    verify()
    note=read(DECODED)
    assert note["spec"]==dict(rule=sha(LAW),training=sha(SIGNED),assignment=plan(),stage="later")
    out=note["rows"]
    for seed in SEEDS:
        group=[r for r in out if r["seed"]==seed]
        h=sha(path(seed))
        for (t,i),r in zip(queries("later"),group,strict=True):
            key_=coded(h,same_prompt(t,i),0)
            expect=newrow(t,"later",i,new_tag(PRIORITY,seed),key_,r["raw"])
            assert all(r[k]==v for k,v in expect.items())
    return out


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",choices=("pre","fit","generate"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    opt=cli.parse_args()
    REPLAY.mkdir(exist_ok=True,parents=True)
    with (REPLAY/(opt.job+".lock")).open("a+")as fd:
        flock(fd,LOCK_EX|LOCK_NB)
        if opt.job=="pre":
            print(register())
            print(sum(x["reverse"]for x in assignment_flip("first",SEEDS[0])))
        elif opt.job=="fit":
            print({k:sum(x["reverse"]for x in v)for k,v in train_priority(opt.physical).items()})
        else:print(decode_priority(opt.physical))
