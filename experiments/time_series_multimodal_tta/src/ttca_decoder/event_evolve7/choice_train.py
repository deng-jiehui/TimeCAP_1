"""Teach which search result to open with first-block preferences, keeping the forecaster untouched."""
from choice_reader import *
from edition_fit import credits,REWARD as REWARD_FILE
import retrieval_train as rt

PAIR_LOG=SEARCH/"opening_pairs.json"
READY=SEARCH/"opening_adapters.json"
STATES=WIRE_CACHE/"opening_states"


def which(row):
    assert row["first"]
    gold=next(j for j,r in enumerate(row["menu"])if r["rank"]==1)
    assert row["first"]==row["menu"][gold]["uid"]
    return CODES[gold]


def preference_sign(left,right):
    assert np.isfinite(left)and np.isfinite(right)
    return 1 if left>right else (-1 if right>left else 0)


def lessons():
    earlier={(r["id"],r["route"]):r for r in credits()}
    bank=complete(A)
    prompt_rows=open_results(A)
    allowed=registered()["use_labels"]
    y={t:raw(t,A)for t in allowed}
    result={};events=[]
    with expanded():
        for r,after in zip(prompt_rows,prepare_(A)["rows"],strict=True):
            k=r["id"],r["route"]
            t,i=r["task"],r["i"]
            first=earlier[k]
            assert after["id"]==k[0]and after["route"]==k[1]and r["stage"]==A
            assert first["query"]==after["query"]==r["query"]
            objective="impact"if t in allowed else "relevance"
            sign=0
            duplicate=False
            old=first[objective]
            observed=old
            if r["decision"]in ("switch",SKIP):
                assert r["first"]!=after["uid"] and after["uid"]==r["chosen"]["uid"]
                if t in allowed:
                    p=data(t,A)["p"][:,i]
                    post=update(p,after,bank)
                    observed=float(one_reward(p,post,y[t][i]).mean())
                else:observed=info(after,bank)["relevance"]
                sign=preference_sign(observed,old)
                if sign:
                    initial=which(r)
                    preferred,rejected=(r["letter"],initial) if sign>0 else (initial,r["letter"])
                    assert preferred!=rejected and max(CODES.index(x)for x in (preferred,rejected))<len(r["menu"])
                    key_=r["message"]
                    item=dict(id=k[0],route=k[1],objective=objective,preferred=preferred,
                              rejected=rejected,token=key_)
                    if key_ in result:
                        duplicate=True
                        u=result[key_]
                        assert all(item[f]==u[f]for f in ("id","objective","preferred","rejected"))
                    else:result[key_]=item
            events.append(dict(task=t,id=k[0],query=k[1],choice=r["decision"],objective=objective,preview=observed,
                      original=old,difference=observed-old,order=sign,duplicate=duplicate))
    assert len(events)==107*4
    return list(result.values()),events


def basis():
    return dict(code=sha(Path(__file__)),plan=sha(LAW),pages=sha(QUERIES),default=sha(answers(A,"score")),
        candidate=sha(page_file(A,COLD_CHOICE)),record=sha(path_(A)),replies=[sha(cache_path(A,m))for m in JOBS],
        training=sha(REWARD_FILE),rng=list(SEEDS),objective="First answer token only. Shared prompt and "
            "final-layer state. The pairwise log-odds are invariant to the common vocabulary normalizer.",
        hyper=HYPER,training_code=sha(HERE/"retrieval_train.py"),actor_code=sha(HERE/"query_lora.py"))


@lru_cache(maxsize=1)
def plan_train():
    spec=basis()
    if not PAIR_LOG.exists():
        start=monotonic()
        pairs,events=lessons()
        assert pairs and all(v["preferred"]!=v["rejected"]for v in pairs)
        publish(PAIR_LOG,dict(spec=spec,pairs=pairs,counts=dict(Counter(v["objective"]for v in pairs)),
               report=table(SEARCH/"opening_feedback.csv",events),seconds=monotonic()-start,utc=utc()))
    v=read(PAIR_LOG)
    assert v["spec"]==spec and v["report"]==sha(SEARCH/"opening_feedback.csv")
    return v


def records_(pairs):
    pages={(a["id"],a["route"]):a for a in offered(A)}
    keys={};context={};targets=[];order=[]
    for row in pairs:
        r=pages[row["id"],row["route"]]
        q=act_context(r);identity=digest(q)
        assert identity==row["token"] and identity not in context
        context[identity]=q
        values=[]
        for side in ("preferred","rejected"):
            answer=row[side]
            sig=digest([identity,answer])
            values.append(sig)
            keys[sig]=q,answer
        targets.append(values)
        order.append(row["objective"])
    return context,keys,targets,order


def state_cache(model,context,jobs):
    # The archived logits alone are not trainable activations. Extract one final token per unique prompt.
    STATES.mkdir(exist_ok=True,parents=True)
    source=digest([sha(PAIR_LOG),REVISION,sha(HERE/"query_lora.py")])
    states={};manifest={}
    order=sorted(context,key=lambda v:(len(context[v]),v))
    for i in range(0,len(order),2):
        pins=order[i:i+2]
        path=STATES/(digest([source,pins])+".pt")
        if not path.exists():
            activations=capture(model,[(context[k],CODES[0])for k in pins])
            saved={}
            for k,v in zip(pins,activations,strict=True):
                assert v["y"].tolist()[0]==model.codes[0]
                saved[k]={j:v[j][:1].clone()for j in ("u","x")}
            write_tensor(path,saved)
        batch=torch.load(path,weights_only=True,map_location="cpu")
        assert list(batch)==pins
        for v in batch.values():
            assert all(len(v[k])==1 and torch.isfinite(v[k]).all()for k in ("u","x"))
        states.update(batch);manifest[path.name]=sha(path)
        if not i%40 or i+2>=len(order):print(utc(),"prefix states",len(states),"/",len(order),flush=True)
    features={}
    for h,(prompt_,answer)in jobs.items():
        idx=CODES.index(answer)
        features[h]=dict(states[digest(prompt_)],y=torch.tensor([model.codes[idx]],dtype=torch.long))
    return features,digest(manifest)


def checkpoint_(seed):
    assert seed in SEEDS
    return SEARCH/f"open_r{RANK}_lr2e4_b{BATCH}_s{seed}.pt"


def feature_key_(_):return dict(decisions=sha(PAIR_LOG),version=sha(Path(__file__)))


def weights_for(seed):
    v=read(READY)
    assert v["source"]==sha(PAIR_LOG) and v["core"]==sha(Path(__file__))
    dest=checkpoint_(seed)
    sig=dest.with_suffix(".json")
    assert v["weights"][str(seed)]==sha(sig)
    note=read(sig)
    assert note["weights"]==sha(dest) and note["spec"]["training"]==v["order"]
    assert note["spec"]["seed"]==seed and note["spec"]["n"]==len(plan_train()["pairs"])
    assert note["spec"]["source"]==""
    return dest


def optimize_(physical):
    start=monotonic()
    rows=plan_train()["pairs"]
    ctx,jobs,pairs,types=records_(rows)
    if not READY.exists():
        hardware(physical)  # ustc physical 0/1 -> logical 2/3; Model additionally checks visible card and UUID.
        model=Model(SEARCH/"optimize.sqlite",physical)
        model.model.requires_grad_(False)
        mask_model(model)
        try:
            features,signature=state_cache(model,ctx,jobs)
            with patch.multiple(rt,checkpoint=lambda s,k,b:checkpoint_(b),feature_key=feature_key_):
                for seed in SEEDS:fit(model,A,TRAINED_CHOICE,seed,pairs,types,features,jobs)
        finally:model.close()
        hashes={str(seed):sha(checkpoint_(seed).with_suffix(".json"))for seed in SEEDS}
        publish(READY,dict(source=sha(PAIR_LOG),core=sha(Path(__file__)),weights=hashes,order=digest(pairs),
                   state=signature,device=model.device,seconds=monotonic()-start,utc=utc()))
    for seed in SEEDS:weights_for(seed)
    return len(rows)


def probe_():
    assert preference_sign(.5,.3)==1 and preference_sign(.1,.3)==-1 and preference_sign(.2,.2)==0
    examples=[]
    for a in offered(A):
        if len(a["menu"])<=1:continue
        best=which(a)
        other=next(CODES[j]for j,v in enumerate(a["menu"])if not v["uid"])
        if any(r["token"]==a["message"]for r in examples):continue
        examples.append(dict(id=a["id"],route=a["route"],preferred=best,rejected=other,
                             objective="synthetic",token=a["message"]))
    ctx,jobs,pairs,_=records_(examples)
    assert len(ctx)==len(pairs)==len(jobs)//2
    return len(ctx)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("job",choices=("probe","plan","fit","check"))
    p.add_argument("--physical",type=int,choices=(0,1))
    opt=p.parse_args()
    with lock_("training"):
        if opt.job=="probe":print(probe_())
        elif opt.job=="plan":print(plan_train()["counts"])
        else:
            if opt.job=="check":assert READY.exists()
            print(optimize_(opt.physical))
