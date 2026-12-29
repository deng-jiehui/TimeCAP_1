"""Train the news query author on preferences that survive a change in which result is opened."""
from choice_train import *
import edition_fit as ef
import csv

SUPPORT="consistent"
SHUFFLE="matched"
PLANS=(SUPPORT,SHUFFLE)
RETAIN=RUN/"question_stability"
CONFIGURE=RETAIN/"design.json"
ASSIGNED=RETAIN/"first.json"
FITTED=RETAIN/"weights.json"
WRITTEN=RETAIN/"generation.json"
R_CACHE=WIRE_CACHE/"replicated_evidence"


def exclusive(name):
    RETAIN.mkdir(exist_ok=True,parents=True)
    f=(RETAIN/(name+".lock")).open("a+")
    flock(f,LOCK_EX|LOCK_NB)
    return f


@lru_cache(maxsize=2)
def register_study(create=False):
    verify_weights()
    old=registered()
    plan_train()
    spec=dict(code=sha(Path(__file__)),first=sha(ef.REWARD),opener=sha(LAW),witness=sha(PAIR_LOG),
         data=sha(path_(A)),frozen=[sha(cache_path(A,j))for j in JOBS],reference=sha(ef.CONTRACT),
         settings=HYPER,seed=SEED,model=REVISION,temperature=0,top_p=1,limit=LIMIT,
         training=list(SEEDS),eligible=old["use_labels"],groups=list(PLANS),
         design="For each existing pair of questions in the first training period, compare the actual return "
          "from reading the top hit and the actual return from opening one result via the untrained preview. "
          "Use the same criterion in both comparisons. Retain only the original strictly positive preferences "
          "that remain strictly positive on the second reading. Existing STOP has zero return. Preserve the "
          "original question text, task, objective, order and optimizer. Match a random subset by task and "
          "objective in the same order, with a single fixed draw shared over the three training seeds.",
         target="Replay all 107 second training origins and each seed with one generated question and a "
          "single first hit on the edited corpus. Compare consistent vs matched, full refit, automatic, "
          "untrained query, old corpus policy and fixed routine. Paired calendar blocks 8/4/16, 20000 draws. "
          "Report verified answers, skipped or invalid, exact fallbacks and change in half Brier loss only "
          "where eligible. Training diagnostics only. Do not use assessed or original test labels.")
    if not CONFIGURE.exists():
        assert create and not ASSIGNED.exists()
        publish(CONFIGURE,dict(spec=spec,utc=utc()))
    assert read(CONFIGURE)["spec"]==spec
    return spec


def contrast_records():
    # Reuse the opening results and first-period rewards. This comparison never loads new outcomes.
    bank=complete(A)
    previous=top_rows(A)
    following={(z["id"],z["route"]):z for z in prepare_(A)["rows"]}
    with (SEARCH/"opening_feedback.csv").open()as f:diff={(r["id"],r["query"]):r for r in csv.DictReader(f)}
    assert previous.keys()==following.keys()==diff.keys()
    def values(row,name):
        route=row[name]
        if route=="abstain":
            assert row["objective"]=="impact"
            return 0.,0.
        key=row["id"],route
        if row["objective"]=="impact":
            stored=diff[key]
            assert stored["objective"]=="impact"and row["task"]in registered()["use_labels"]
            return float(stored["original"]),float(stored["preview"])
        assert row["objective"]=="relevance"
        return tuple(info(x[key],bank)["relevance"]for x in (previous,following))
    lines=[]
    with expanded():
        for index_,r in enumerate(ef.decide()["pairs"]):
            a,b=values(r,"positive"),values(r,"negative")
            assert a[0]==r["best"] and b[0]==r["worst"] and a[0]>b[0] and r["stage"]==A
            lines.append(dict(task=r["task"],id=r["id"],objective=r["objective"],position=index_,
                     first=a[0]-b[0],preview=a[1]-b[1],consistent=a[1]>b[1],tie=a[1]==b[1],reversed=a[1]<b[1]))
    return lines


def paired_control(rows):
    strata=defaultdict(list)
    rng=np.random.default_rng(SEED)
    group=lambda x:(x["task"],x["objective"])
    for x in rows:strata[group(x)].append(x["position"])
    selected=set()
    for _,indices in sorted(strata.items()):
        size=sum(rows[i]["consistent"]for i in indices)
        selected.update(int(i)for i in rng.choice(indices,size=size,replace=False))
    result=[dict(x,matched=x["position"]in selected)for x in rows]
    assert Counter(group(x)for x in result if x[SUPPORT])==Counter(group(x)for x in result if x[SHUFFLE])
    return result


@lru_cache(maxsize=1)
def allocate():
    register_study()
    if not ASSIGNED.exists():
        t0=monotonic()
        examples=paired_control(contrast_records())
        which_={k:[x["position"]for x in examples if x[k]]for k in PLANS}
        assert len(which_[SUPPORT])==len(which_[SHUFFLE])>0 and which_[SUPPORT]!=which_[SHUFFLE]
        log=table(RETAIN/"changes.csv",examples)
        publish(ASSIGNED,dict(plan=sha(CONFIGURE),picks=which_,report=log,utc=utc(),seconds=monotonic()-t0))
    z=read(ASSIGNED)
    assert z["plan"]==sha(CONFIGURE)and z["report"]==sha(RETAIN/"changes.csv")
    return z["picks"]


def setup_(s):
    assert s==A
    return dict(treatment=sha(ASSIGNED),encoder=sha(ef.CONTRACT),design=sha(CONFIGURE))


def store_policy(group,b):
    assert group in PLANS and b in SEEDS
    return RETAIN/f"query_{group}_r{RANK}_lr2e4_b{BATCH}_s{b}.pt"


def load_data():
    jobs,new,_,pairs,order=ef.derive(ef.decide()["pairs"])
    assert digest(pairs)==read(ef.CONTRACT)["paired"]
    attrs={g:([pairs[i]for i in ix],[order[i]for i in ix])for g,ix in allocate().items()}
    return jobs,new,attrs


def check_training():
    _,_,groups=load_data()
    rc=read(FITTED)
    assert rc["inputs"]==setup_(A)
    for g,(pairs,order)in groups.items():
        for b in SEEDS:
            dest=store_policy(g,b)
            file=dest.with_suffix(".json")
            assert rc["hashes"][dest.name]==sha(file)
            v=read(file)
            spec=v["spec"]
            assert spec["training"]==digest(pairs)and spec["groups"]==dict(Counter(order))
            assert spec["n"]==len(pairs)and spec["seed"]==b and spec["policy"]==g
            assert spec["setup"]==setup_(A)and spec["parameters"]==HYPER and spec["source"]==""
            assert v["weights"]==sha(dest)
    return rc


def fit_all(device):
    if FITTED.exists():return check_training()
    t0=monotonic()
    jobs,extra,groups=load_data()
    # Reopen existing last-layer activations without repeating teacher forcing.
    for root,record in ((rt.FEATURE_DIR,weights_ready(A).parent/"features.json"),
                        (WIRE_CACHE/"features",WIRES/"features.json")):
        if root==WIRE_CACHE/"features"and not extra:continue
        for filename,sig in read(record)["info"]["files"].items():assert sha(root/A/filename)==sig
    hardware(device)  # ustc physical RTX 3090 0/1 mapped by the shared launcher to logical 2/3.
    llm=Model(RETAIN/"fit.sqlite",device)
    try:
        llm.model.requires_grad_(False)
        features=capture_saved(llm,A,jobs)
        if extra:
            with patch.multiple(rt,FEATURE_DIR=WIRE_CACHE/"features",feature_key=ef.setup,weights_ready=lambda _:ef.CONTRACT):
                features.update(capture_saved(llm,A,extra))
        def target(s,k,b):
            assert s==A
            return store_policy(k,b)
        with patch.multiple(rt,checkpoint=target,feature_key=setup_):
            for g,(pairs,order)in groups.items():
                for seed in SEEDS:fit(llm,A,g,seed,pairs,order,features,{**jobs,**extra})
    finally:llm.close()
    files={p.name:sha(p.with_suffix(".json"))for g in PLANS for p in (store_policy(g,b)for b in SEEDS)}
    publish(FITTED,dict(inputs=setup_(A),hashes=files,utc=utc(),device=llm.device,seconds=monotonic()-t0))
    return check_training()


def leads_path(group,b):
    return RETAIN/(new_tag(group,b)+".json")


def generated_group(group,device=None,verify=False):
    assert group in PLANS
    check_training()
    note=RETAIN/(group+"_closed.json")
    if verify:assert note.exists()
    start=monotonic()
    llm=None
    files={}
    dataset=[]
    try:
        for b in SEEDS:
            model=store_policy(group,b)
            h=sha(model)
            tag=new_tag(group,b)
            out=leads_path(group,b)
            sig=dict(trained=sha(FITTED),seed=b,policy=group,model=h)
            if out.exists():rows=fetch_rows(out,B,tag,sig)
            else:
                assert not note.exists()and device in (0,1)
                if llm is None:
                    hardware(device)  # ustc physical 0/1 -> logical 2/3. Model verifies the visible RTX 3090.
                    llm=Model(RETAIN/(group+".sqlite"),device)
                    llm.model.requires_grad_(False)
                adapter=load_adapter(llm.model,model).eval()
                with updated(),intercept(llm.model,adapter),patch.object(llm,"key",lambda q,n:coded(h,q,n)):
                    rows=write(llm,B,tag,out,signature=sig)
                del adapter
            with updated():
                for row in rows:
                    assert row["key"]==coded(h,prompt(row["task"],B,row["i"]),0)
            files[tag]=sha(out)
            dataset.extend(rows)
    finally:
        if llm:llm.close()
    if not note.exists():
        publish(note,dict(training=sha(FITTED),files=files,utc=utc(),seconds=monotonic()-start))
    z=read(note)
    assert z["training"]==sha(FITTED)and z["files"]==files and len(dataset)==107*len(SEEDS)
    return dataset


@lru_cache(maxsize=1)
def authored():
    samples=[a for g in PLANS for a in generated_group(g,verify=True)]
    record=dict(training=sha(FITTED),leads=digest(samples),episodes=len(samples),
                storage={k:sha(RETAIN/(k+"_closed.json"))for k in PLANS})
    if not WRITTEN.exists():publish(WRITTEN,dict(spec=record,utc=utc()))
    assert read(WRITTEN)["spec"]==record
    return samples


def synthetic_():
    vals=[]
    for x in range(12):
        vals.append(dict(task=str(x//6),objective=str(x%2),consistent=x%3!=0,position=x))
    assert paired_control(vals)==paired_control(vals)
    assert sum(r["matched"]for r in paired_control(vals))==8
    return len(vals)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("dry","design","fit",*PLANS,"check","verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    args=cli.parse_args()
    with exclusive(args.mode if args.mode in PLANS else "fit"):
        if args.mode=="dry":print(synthetic_())
        elif args.mode=="design":
            register_study(True)
            print({k:len(v)for k,v in allocate().items()})
        elif args.mode=="fit":print(len(fit_all(args.physical)["hashes"]))
        elif args.mode=="check":print(len(check_training()["hashes"]))
        elif args.mode=="verify":print(Counter(r["status"]for r in authored()))
        else:print(Counter(r["status"]for r in generated_group(args.mode,args.physical)))
