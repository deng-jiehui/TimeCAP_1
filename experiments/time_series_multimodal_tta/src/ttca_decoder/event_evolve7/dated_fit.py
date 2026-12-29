"""Train one set of weights per distinct as-of question history. No future or outcome supervision."""
from dated_plan import *

MODELS_=CALRUN/"models"


def date_ckpt(g,h,b):
    assert g in ALGOS and b in SEEDS and h in material_()["sets"]
    return MODELS_/f"{g}_{h}_r{RANK}_lr2e4_b{BATCH}_s{b}.pt"


def sequence_key(stage):
    assert stage==A
    return dict(history=sha(CHRON),rule=sha(CALENDAR),fit=sha(Path(__file__)),activation=sha(ef.CONTRACT))


@lru_cache(maxsize=1)
def credit_sets():
    data_=material_()
    pairs=ef.decide()["pairs"]
    jobs,extra,_,order,kinds=ef.derive(pairs)
    cfg={}
    for h,groups in data_["sets"].items():
        first_cut=min(a["cut"]for a in data_["slots"].values()if a["history"]==h)
        for g in ALGOS:
            ids=groups[g]
            assert ids==sorted(set(ids))and all(kinds[i]=="relevance"for i in ids)
            latest=0
            for i in ids:
                r=pairs[i]
                t=r["task"]
                end=int(data(t,A)["end"][r["i"]])
                assert r["stage"]==A and end<first_cut and r["objective"]=="relevance"
                latest=max(end,latest)
            assert latest>0
            cfg[g,h]=dict(pairs=[order[i]for i in ids],count=len(ids),last=latest,first=first_cut)
    assert len(set(digest(x["pairs"])for x in cfg.values()))==len(cfg)
    return cfg,jobs,extra


def verify_encoded(folder,manifest):
    state=read(manifest)["info"]
    for name,signature in state["files"].items():assert sha(folder/A/name)==signature


def cache_(llm,jobs,extra):
    verify_encoded(rt.FEATURE_DIR,weights_ready(A).parent/"features.json")
    features=capture_saved(llm,A,jobs)
    if extra:
        verify_encoded(WIRE_CACHE/"features",WIRES/"features.json")
        with patch.multiple(rt,FEATURE_DIR=WIRE_CACHE/"features",feature_key=ef.setup,weights_ready=lambda _:ef.CONTRACT):
            features.update(capture_saved(llm,A,extra))
    return features


@lru_cache(maxsize=1)
def verify_dated():
    assert WEIGHTSET.exists()
    report=read(WEIGHTSET)
    assert report["binding"]==sequence_key(A)
    cfg,_,_=credit_sets()
    for (g,h),choice in cfg.items():
        for b in SEEDS:
            p=date_ckpt(g,h,b)
            note=p.with_suffix(".json")
            assert sha(note)==report["metadata"][p.name]
            mark=read(note)
            assert sha(p)==mark["weights"]
            exp=mark["spec"]
            assert exp["policy"]==g+"_"+h and exp["groups"]=={"relevance":choice["count"]}
            assert exp["training"]==digest(choice["pairs"])and exp["parameters"]==HYPER and exp["seed"]==b
            assert exp["source"]==""and exp["setup"]==sequence_key(A)
    return report


def fit_dated(physical):
    if WEIGHTSET.exists():return verify_dated()
    cfg,jobs,extra=credit_sets()
    MODELS_.mkdir(exist_ok=True,parents=True)
    start=monotonic()
    hardware(physical)  # ustc physical 0/1 is visible as 2/3; shared runner checks the RTX 3090 and UUID.
    llm=Model(CALRUN/"training.sqlite",physical)
    checks={}
    try:
        llm.model.requires_grad_(False)
        features=cache_(llm,jobs,extra)
        prompts={**jobs,**extra}
        def target(s,name,b):
            g,h=name.split("_")
            assert s==A and (g,h)in cfg
            return date_ckpt(g,h,b)
        with patch.multiple(rt,checkpoint=target,feature_key=sequence_key):
            for (g,h),group in sorted(cfg.items(),key=lambda z:z[1]["first"]):
                pairs=group["pairs"]
                # Both the optimization and the independent forward-probe see only this admissible subset.
                actual={k:prompts[k]for ab in pairs for k in ab}
                data_={k:features[k]for k in actual}
                for b in SEEDS:
                    fit(llm,A,g+"_"+h,b,pairs,["relevance"]*len(pairs),data_,actual)
                    path=date_ckpt(g,h,b)
                    checks[path.name]=sha(path.with_suffix(".json"))
    finally:llm.close()
    publish(WEIGHTSET,dict(binding=sequence_key(A),metadata=checks,utc=utc(),device=llm.device,seconds=monotonic()-start))
    return verify_dated()


def batches():
    table=material_()["slots"]
    groups=defaultdict(list)
    for t,i in queries(B):
        x=data(t,B)
        row=table[str(x["ids"][i])]
        assert row["task"]==t and row["i"]==i and row["last"]<row["cut"]==x["times"][i]
        groups[row["history"]].append((t,i))
    return sorted(groups.items(),key=lambda z:min(int(data(t,B)["times"][i]) for t,i in z[1]))


def generated_at(g,seed,h):
    return CALRUN/f"{new_tag(g,seed)}_{h}.json"


def subset_query(llm,model,h,tag,pairs,stamped):
    signature=sha(model)
    spec=dict(training=sha(WEIGHTSET),adapter=signature,prefix=h,written=digest(pairs),policy=tag)
    jobs=[(prompt(t,B,i),0)for t,i in pairs]
    if not stamped.exists():
        assert llm is not None
        t0=monotonic()
        adapter=load_adapter(llm.model,model).eval()
        with updated(),intercept(llm.model,adapter),patch.object(llm,"key",lambda q,n:coded(signature,q,n)):
            raw_=llm.run(B+" "+tag+" "+h,list(jobs))
        del adapter
        rows=[newrow(t,B,i,tag,k,a)for (t,i),(k,a)in zip(pairs,raw_,strict=True)]
        publish(stamped,dict(spec=spec,rows=rows,utc=utc(),seconds=monotonic()-t0))
    out=read(stamped)
    assert out["spec"]==spec
    with updated():
        for a,(t,i),(txt,n)in zip(out["rows"],pairs,jobs,strict=True):
            assert a==newrow(t,B,i,tag,coded(signature,txt,n),a["raw"])
            assert material_()["slots"][a["id"]]["history"]==h
    return out["rows"]


def group_questions(g,physical=None,verify=False):
    verify_dated()
    start=monotonic()
    file=CALRUN/(g+"_leads.json")
    if verify:assert file.exists()
    llm=None
    index={};rows=[]
    try:
        for h,subset in batches():
            for b in SEEDS:
                p=generated_at(g,b,h)
                if not p.exists():
                    assert not file.exists()
                    if llm is None:
                        hardware(physical)  # USTC physical 0/1 -> logical CUDA 2/3; only verified RTX 3090.
                        llm=Model(CALRUN/(g+".sqlite"),physical)
                        llm.model.requires_grad_(False)
                samples=subset_query(llm,date_ckpt(g,h,b),h,new_tag(g,b),subset,p)
                rows.extend(samples)
                index[p.name]=sha(p)
    finally:
        if llm:llm.close()
    assert len(rows)==len({(r["tag"],r["id"])for r in rows})==107*len(SEEDS)
    binding=dict(source=sha(WEIGHTSET),group=g,index=index)
    if not file.exists():
        publish(file,dict(spec=binding,seconds=monotonic()-start,device=llm.device if llm else None,utc=utc()))
    assert read(file)["spec"]==binding
    return rows


@lru_cache(maxsize=1)
def calendar_questions():
    rows=[a for g in ALGOS for a in group_questions(g,verify=True)]
    spec=dict(learner=sha(WEIGHTSET),groups={g:sha(CALRUN/(g+"_leads.json"))for g in ALGOS},output=digest(rows))
    if not MADE.exists():publish(MADE,dict(spec=spec,utc=utc()))
    assert read(MADE)["spec"]==spec
    return rows


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("op",choices=("preflight","train","check",*ALGOS,"verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    args=cli.parse_args()
    with session_(args.op if args.op in ALGOS else "fit"):
        if args.op=="preflight":
            cfg,_,_=credit_sets()
            print(len(cfg),[len(g)for h,g in batches()])
        elif args.op=="train":print(len(fit_dated(args.physical)["metadata"]))
        elif args.op=="check":print(len(verify_dated()["metadata"]))
        elif args.op=="verify":print(Counter(r["status"]for r in calendar_questions()))
        else:print(Counter(r["status"]for r in group_questions(args.op,args.physical)))
