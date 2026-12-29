"""Change the wording of the selected positive queries only. All other training inputs are identical."""
from reask_replay import *
import retrieval_train as rt

REGIME=LESSONS/"adapter_input.json"
FITS=LESSONS/"adapters.json"
OUTPUT=LESSONS/"transfer.json"


def original_jobs():
    # Exactly the original question prompts, including the original training table of contents.
    prompts,g=training_set(TRAIN)
    allpairs=pair_for(TRAIN,PRIZE,SEEDS[0])
    pairs,targets=g[PRIZE,SEEDS[0]]
    for seed in SEEDS:
        assert g[PRIZE,seed]==(pairs,targets)
        prior=read(checkpoint(TRAIN,PRIZE,seed).with_suffix(".json"))["spec"]
        assert prior["training"]==digest(pairs) and prior["n"]==len(allpairs)==len(pairs)
    return prompts,pairs,targets,allpairs


def shape():
    rewrites=corrections()
    jobs,original,order,allpairs=original_jobs()
    groups={PRIZE:original}
    aliases={}
    added={}
    for arm in REFORM:
        pairs=[]
        for j,(a,b) in enumerate(original):
            proposal=rewrites[arm].get(str(j))
            if proposal:
                q=jobs[a][0]
                assert jobs[b][0]==q and jobs[a][1]==allpairs[j]["preferred"]
                assert proposal!=allpairs[j]["rejected"] and decode(proposal)[0]=="search"
                h=digest([q,proposal])
                if h not in jobs:added[h]=q,proposal
                a=h
            pairs.append([a,b])
        assert len(pairs)==len(original) and [b for _,b in pairs]==[b for _,b in original]
        aliases[arm]=next((m for m,known in groups.items()if known==pairs),arm)
        groups[arm]=pairs
    return jobs,added,groups,aliases,order


def setup_fit():
    jobs,added,groups,aliases,order=shape()
    spec=dict(rule=sha(RULE),corrections=sha(CORRECTIONS),program=sha(Path(__file__)),seeds=list(SEEDS),
             first=sha(weights_ready(TRAIN)),job_hash=digest(sorted(jobs)),added=digest(sorted(added)),
             parameters=HYPER,owners=aliases,count=len(order),size=len(added),order=digest(order),
             training={p:digest(g)for p,g in groups.items()},method="identical pairs except revised preferred text")
    if not REGIME.exists():
        assert not FITS.exists()
        publish(REGIME,dict(spec=spec,utc=utc()))
    assert read(REGIME)["spec"]==spec
    return jobs,added,groups,aliases,order


def adapter_file(arm,b):
    if arm==PRIZE:return checkpoint(TRAIN,PRIZE,b)
    assert arm in REFORM and b in SEEDS
    return LESSONS/f"{arm}_r{RANK}_lr2e4_b{BATCH}_s{b}.pt"


def lesson_features(_):return dict(registration=sha(REGIME),first=feature_key(TRAIN))


@lru_cache(maxsize=1)
def confirm_fit():
    record=read(FITS)
    assert record["fingerprint"]==sha(REGIME)
    setup=read(REGIME)["spec"]
    assert setup["program"]==sha(Path(__file__)) and setup["corrections"]==sha(CORRECTIONS)
    assert setup["first"]==sha(weights_ready(TRAIN)) and setup["rule"]==sha(RULE)
    assert record["owners"]==setup["owners"]
    for label,arm in record["owners"].items():
        for seed in SEEDS:
            p=adapter_file(arm,seed)
            entry=p.with_suffix(".json")
            row=read(entry)
            assert sha(entry)==record["entries"][new_tag(label,seed)]
            assert sha(p)==row["weights"] and row["spec"]["training"]==setup["training"][label]
            assert row["spec"]["seed"]==seed and row["spec"]["parameters"]==HYPER
    return record["owners"]


def optimize(physical):
    if FITS.exists():return confirm_fit()
    start=monotonic()
    jobs,added,groups,owners,order=setup_fit()
    actual=[m for m in REFORM if owners[m]==m]
    device=None
    if actual:
        # Use the same final layer, learning rate, order, tokenizer and optimizer as the original 9B.
        hardware(physical)  # Physical 0 or 1 remapped by launcher to CUDA 2 or 3 on ustc. RTX 3090 only.
        llm=Model(LESSONS/"fit.sqlite",physical)
        device=llm.device
        llm.model.requires_grad_(False)
        try:
            features=capture_saved(llm,TRAIN,jobs)
            with patch.object(rt,"feature_key",lesson_features):
                if added:
                    with patch.multiple(rt,FEATURE_DIR=LEARN_INDEX/"features",weights_ready=lambda _:FITS):
                        features.update(capture_saved(llm,TRAIN,added))
                for arm in actual:
                    with patch.object(rt,"checkpoint",lambda s,m,b:adapter_file(m,b)):
                        for seed in SEEDS:
                            fit(llm,TRAIN,arm,seed,groups[arm],order,features,{**jobs,**added})
        finally:llm.close()
    entries={new_tag(label,seed):sha(adapter_file(arm,seed).with_suffix(".json"))
               for label,arm in owners.items()for seed in SEEDS}
    publish(FITS,dict(entries=entries,owners=owners,fingerprint=sha(REGIME),utc=utc(),
                      seconds=monotonic()-start,device=device))
    return confirm_fit()


def transfer_key(label,b):
    owner=confirm_fit()[label]
    return dict(policy=label,owner=owner,training=TRAIN,stage=TRANSFER,seed=b,
                checkpoint=sha(adapter_file(owner,b)),source=sha(FITS),program=sha(Path(__file__)))


def generated(label,b):
    return LESSONS/(new_tag(label,b)+".json")


def transfers():
    control=confirm_fit()
    note=read(OUTPUT)
    assert note["training"]==sha(FITS) and note["existing"]==sha(SELECTED/TRANSFER/"complete.json")
    rows=[]
    for label,owner in control.items():
        for seed in SEEDS:
            tag=new_tag(label,seed)
            key_=transfer_key(label,seed)
            p=generated(label,seed)
            assert note["shas"][tag]==sha(p)
            group=fetch_rows(p,TRANSFER,tag,key_)
            with updated():
                for r in group:
                    assert r["key"]==coded(key_["checkpoint"],prompt(r["task"],TRANSFER,r["i"]),0)
            rows.extend(group)
    assert len(rows)==len(REFORM)*len(SEEDS)*len(list(queries(TRANSFER)))
    return rows


def generate_transfers(physical):
    if OUTPUT.exists():return len(transfers())
    start=monotonic()
    owners=confirm_fit()
    originals=ensure(TRANSFER,PRIZE)
    llm=None
    hashes={};known={}
    try:
        for b in SEEDS:
            p=SELECTED/TRANSFER/(new_tag(PRIZE,b)+".json")
            assert originals["outputs"][new_tag(PRIZE,b)]==sha(p)
            known[sha(adapter_file(PRIZE,b))]=read(p)["leads"]
        for label,policy in owners.items():
            for b in SEEDS:
                tag=new_tag(label,b)
                sig=transfer_key(label,b)
                d=sig["checkpoint"]
                p=generated(label,b)
                if not p.exists()and d in known:
                    copied=[dict(r,tag=tag)for r in known[d]]
                    publish(p,dict(spec=key(TRANSFER,tag,sig),leads=copied,reused=d,seconds=0.,utc=utc()))
                if p.exists():rows=fetch_rows(p,TRANSFER,tag,sig)
                else:
                    if not llm:
                        hardware(physical)  # Physical 0/1 -> CUDA 2/3, verified before model load.
                        llm=Model(LESSONS/"transfer.sqlite",physical)
                        llm.model.requires_grad_(False)
                    adapter=load_adapter(llm.model,adapter_file(policy,b)).eval()
                    with updated(),intercept(llm.model,adapter),patch.object(llm,"key",lambda q,n:coded(d,q,n)):
                        rows=write(llm,TRANSFER,tag,p,signature=sig)
                    del adapter
                hashes[tag]=sha(p)
                known[d]=rows
                print(utc(),tag,Counter(r["status"]for r in rows),flush=True)
    finally:
        if llm:llm.close()
    publish(OUTPUT,dict(training=sha(FITS),existing=sha(SELECTED/TRANSFER/"complete.json"),
              shas=hashes,utc=utc(),seconds=monotonic()-start,device=llm.device if llm else None))
    return len(transfers())


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",choices=("plan","fit","generate","verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    a=cli.parse_args()
    with enter("optimize"):
        if a.job=="plan":print(setup_fit()[3],read(REGIME)["spec"]["size"])
        elif a.job=="fit":print(optimize(a.physical))
        elif a.job=="generate":print(generate_transfers(a.physical))
        else:print(confirm_fit(),len(transfers()))
